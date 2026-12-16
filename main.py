import argparse
import asyncio
import logging
import os
import time
from datetime import datetime, timezone
from typing import Literal

import dotenv
import httpx

# Runtime helpers (env validation, banners, dependency-warning suppression).
from bot_helpers import (
    check_environment,
    print_run_summary_banner,
    print_startup_banner,
    silence_noisy_dependencies,
)

silence_noisy_dependencies()

from forecasting_tools import (
    AskNewsSearcher,
    BinaryQuestion,
    ForecastBot,
    GeneralLlm,
    MetaculusClient,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    DateQuestion,
    DatePercentile,
    Percentile,
    ConditionalQuestion,
    ConditionalPrediction,
    PredictionTypes,
    PredictionAffirmed,
    BinaryPrediction,
    PredictedOptionList,
    ReasonedPrediction,
    SmartSearcher,
    clean_indents,
    structure_output,
)

import free_news  # free news headlines for the research step (no API keys)

dotenv.load_dotenv()
logger = logging.getLogger(__name__)


def _out_for_the_day(error: Exception) -> bool:
    """True if a model error means the model won't work again today: its daily
    free quota is used up ("PerDay" on Gemini, "per-day" on OpenRouter), it has
    no free quota at all ("limit: 0"), it doesn't exist, or (for a paid model)
    the account is out of credit."""
    text = f"{type(error).__name__}: {error}"
    return any(
        marker in text
        for marker in (
            "PerDay", "per day", "per-day", "limit: 0", "NotFoundError",
            "Payment Required", "nsufficient credits",  # paid model, no credit left
        )
    )


class PacedLlm(GeneralLlm):
    """A GeneralLlm that spaces out requests across the whole bot.

    OpenRouter allows 20 requests a minute on its free models. On Nov 30
    MiniBench opened 11 questions at once, and forecasting them together ran
    into that limit and lost a question. Every model call, retries included,
    goes through _mockable_direct_call_to_model, so pacing it keeps the bot at
    or under 60 / PACE_SECONDS requests a minute.
    """

    PACE_SECONDS = 4.0  # at most 15 requests a minute
    _next_start = 0.0
    # Models that have run out of free requests until their daily reset.
    _out_for_today: set[str] = set()
    _paid_requests = 0  # requests to PAID_MODELS in this run
    _timeouts: dict[str, int] = {}  # timed-out requests per model in this run
    TIMEOUTS_BEFORE_SKIPPING = 2

    def __init__(
        self, model: str, fallback_models: list[str] | None = None, **kwargs
    ):
        super().__init__(model=model, **kwargs)
        self._fallback_models = list(fallback_models or [])
        self._init_kwargs = kwargs

    async def invoke(self, prompt, system_prompt=None):
        # If this model fails (after its own retries), try the next one in
        # the list, so a busy or rate-limited model never costs a forecast.
        # A model that is out of free requests for the day (Gemini's free tier
        # allows 20 a day per model) is skipped for the rest of the run rather
        # than tried, and failed, on every request.
        if (
            self.model in PAID_MODELS
            and PacedLlm._paid_requests >= PAID_REQUESTS_PER_RUN
            and self.model not in PacedLlm._out_for_today
        ):
            PacedLlm._out_for_today.add(self.model)
            logger.info(
                f"{self.model}: {PAID_REQUESTS_PER_RUN} paid requests this run, "
                "the most allowed; using the free models for the rest of it"
            )
        if self.model not in PacedLlm._out_for_today:
            if self.model in PAID_MODELS:
                PacedLlm._paid_requests += 1
            try:
                return await self._invoke_riding_out_busy_spells(prompt, system_prompt)
            except Exception as e:  # noqa: BLE001
                if _out_for_the_day(e) and self.model not in PacedLlm._out_for_today:
                    PacedLlm._out_for_today.add(self.model)
                    logger.info(
                        f"{self.model} is out of free requests until its daily "
                        "reset; skipping it for the rest of this run"
                    )
                # A model that keeps timing out (Nemotron Ultra did for 20
                # minutes on Dec 16, each timeout costing ~2 minutes) is
                # skipped for the rest of the run after a couple of them.
                if "Timeout" in type(e).__name__:
                    count = PacedLlm._timeouts.get(self.model, 0) + 1
                    PacedLlm._timeouts[self.model] = count
                    if (
                        count >= PacedLlm.TIMEOUTS_BEFORE_SKIPPING
                        and self.model not in PacedLlm._out_for_today
                    ):
                        PacedLlm._out_for_today.add(self.model)
                        logger.info(
                            f"{self.model} timed out {count} times; skipping it "
                            "for the rest of this run"
                        )
                if not self._fallback_models:
                    raise
                logger.info(
                    f"{self.model} failed ({type(e).__name__}: {str(e)[:300]}); "
                    f"retrying with {self._fallback_models[0]}"
                )
        elif not self._fallback_models:
            raise RuntimeError(f"{self.model} is out of free requests for today")
        next_model, *rest = self._fallback_models
        fallback = PacedLlm(
            model=next_model, fallback_models=rest, **self._init_kwargs
        )
        return await fallback.invoke(prompt, system_prompt)

    BUSY_WAIT_SECONDS = 45

    async def _invoke_riding_out_busy_spells(self, prompt, system_prompt):
        # Gemini sometimes answers 503 "high demand" for a minute or so (2 of 6
        # forecasts fell back to Nemotron that way on Dec 2-3). One more try
        # after a pause usually keeps the forecast on the better model.
        try:
            return await super().invoke(prompt, system_prompt)
        except Exception as e:  # noqa: BLE001
            if "ServiceUnavailable" not in type(e).__name__:
                raise
            logger.info(
                f"{self.model} is busy (503); trying again in {self.BUSY_WAIT_SECONDS}s"
            )
            await asyncio.sleep(self.BUSY_WAIT_SECONDS)
            return await super().invoke(prompt, system_prompt)

    async def _mockable_direct_call_to_model(self, prompt):
        now = time.monotonic()
        start = max(now, PacedLlm._next_start)
        PacedLlm._next_start = start + PacedLlm.PACE_SECONDS
        if start > now:
            await asyncio.sleep(start - now)
        return await super()._mockable_direct_call_to_model(prompt)

    async def _call_litellm(self, prompt):
        # Log which model actually answered (fallbacks and the free router can
        # hand a request to a different one).
        response = await super()._call_litellm(prompt)
        logger.info(f"Model used: {getattr(response, 'model', 'unknown')}")
        return response


# OpenRouter's free router: hands each request to any of its free models.
FREE_MODEL = "openrouter/openrouter/free"
# The strongest free model on OpenRouter. On Nov 30 2026 only 10 models were
# free there, among them a 1.7B Liquid model the router also hands out.
# Nemotron 3 Ultra scores 7.9 on Metaculus's FutureEval model leaderboard
# (Sep 2026; GPT-4o = 0).
STRONG_FREE_MODEL = "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free"
# Backup for the Nemotron roles, free on the Google key with its own (large)
# quota. When Nemotron Ultra timed out for half an hour on Dec 16, the free
# router behind it handed requests to whatever free model it picked, down to a
# 1.7B one; Gemma 4 31B is a steadier second choice (FutureEval 3.3: fine for
# summaries and parsing, last resort for forecasts).
BACKUP_FREE_MODEL = "gemini/gemma-4-31b-it"
# Gemini 3.6 Flash is 4th on that leaderboard (12.7, ahead of GPT-5.6 Sol
# High and Gemini 3.1 Pro), and free with a Google AI Studio key
# (GEMINI_API_KEY), but only 20 requests a day (checked Nov 30 2026; the count
# resets at midnight Pacific time). Google counts gemini-3.5-flash against
# 3.6 Flash's quota, so listing it adds nothing. Gemini 3.7 and 3.8 Flash have
# their own quotas but no FutureEval score yet, and were overloaded for free
# users on Nov 30; Gemini 3 Flash and the Flash Lite models score below
# Nemotron. Add more models here, best first, as FutureEval scores them.
GEMINI_MODELS = ["gemini/gemini-3.6-flash"]

# The same Gemini 3.6 Flash, paid through OpenRouter ($0.75 per million input
# tokens, $3.75 per million output), for forecasts beyond the 20 free ones a
# day: MiniBench opens 30-40 questions a day at the start of each round.
# Mohammed approved this on Dec 16 2026, paid from his OpenRouter credit.
PAID_GEMINI_MODEL = "openrouter/google/gemini-3.6-flash"
PAID_MODELS = {PAID_GEMINI_MODEL}
# He bought $10 of OpenRouter credit (Nov 2026). Paid Gemini stops once this
# key has spent PAID_BUDGET_USD in all, so the balance never hits zero (which
# would block the free models too). Raise it if he adds more credit.
PAID_BUDGET_USD = 9.0
PAID_REQUESTS_PER_RUN = 60  # about $1: a safety cap per run


def openrouter_key_info() -> dict | None:
    """This OpenRouter key's spending and free-request counts, or None."""
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        return None
    try:
        response = httpx.get(
            "https://openrouter.ai/api/v1/key",
            headers={"Authorization": f"Bearer {key}"},
            timeout=20,
        )
        response.raise_for_status()
        return response.json().get("data") or None
    except Exception as e:  # noqa: BLE001
        logger.info(f"Couldn't read the OpenRouter key's spending ({type(e).__name__})")
        return None


def paid_gemini_allowed() -> bool:
    """Whether this run may use paid Gemini: only while the key's all-time
    spending is under PAID_BUDGET_USD (and only if that can be checked)."""
    info = openrouter_key_info()
    if info is None:
        logger.info("Paid Gemini off for this run: couldn't check the spending")
        return False
    spent = float(info.get("usage") or 0)
    today = float(info.get("usage_daily") or 0)
    free = info.get("free_model_daily_requests") or {}
    logger.info(
        f"OpenRouter spending: ${spent:.2f} in all, ${today:.2f} today "
        f"(budget ${PAID_BUDGET_USD:.2f}); free-model requests today: "
        f"{free.get('used', '?')} of {free.get('limit', '?')}"
    )
    if spent >= PAID_BUDGET_USD:
        logger.info("Paid Gemini off: the spending budget is used up")
        return False
    return True


def backup_free_models() -> list[str]:
    """Gemma 4 31B on the Google key, if there is one."""
    return [BACKUP_FREE_MODEL] if os.getenv("GEMINI_API_KEY") else []


def free_model_llms() -> dict:
    """The models for each role, all free and paced to the rate limits.

    Forecasts use Gemini 3.6 Flash: free (GEMINI_API_KEY) while its 20 a day
    last, then paid through OpenRouter within PAID_BUDGET_USD, then Nemotron 3
    Ultra, Gemma 4 31B (Google key) and the free router. Everything else (research summary, parsing,
    summaries) uses Nemotron, keeping Gemini for the forecasts themselves. The researcher
    stays a model name: run_research gives a named model free news headlines
    and Wikipedia background (see free_news.py).
    """
    forecasters = (
        (GEMINI_MODELS if os.getenv("GEMINI_API_KEY") else [])
        + ([PAID_GEMINI_MODEL] if paid_gemini_allowed() else [])
        + [STRONG_FREE_MODEL, *backup_free_models(), FREE_MODEL]
    )
    return {
        "default": PacedLlm(
            model=forecasters[0],
            fallback_models=forecasters[1:],
            temperature=0.3,
            timeout=180,
            allowed_tries=2,
        ),
        "summarizer": PacedLlm(
            model=STRONG_FREE_MODEL, fallback_models=[*backup_free_models(), FREE_MODEL],
            timeout=120, allowed_tries=2
        ),
        "researcher": STRONG_FREE_MODEL,
        "parser": PacedLlm(
            model=STRONG_FREE_MODEL, fallback_models=[*backup_free_models(), FREE_MODEL],
            timeout=120, allowed_tries=2
        ),
    }


def seasonal_tournament_slugs(now: datetime) -> list[str]:
    """Last, this and next FutureEval season, e.g. in December 2026:
    summer-futureeval-2026, fall-futureeval-2026, spring-futureeval-2027.
    Seasons: Spring Jan-Apr, Summer May-Aug, Fall Sep-Dec."""
    seasons = ["spring", "summer", "fall"]
    index = (now.month - 1) // 4
    slugs = []
    for offset in (-1, 0, 1):
        i = index + offset
        year = now.year + (i // 3)
        slugs.append(f"{seasons[i % 3]}-futureeval-{year}")
    return slugs


class FallTemplateBot2026(ForecastBot):
    """
    This is the template bot for the Fall 2026 FutureEval Bot Tournament.
    This is a copy of what is used by Metaculus to run the Metac Bots in our benchmark, provided as a template for new bot makers.
    This template is given as-is, and is use-at-your-own-risk.
    We have covered most test cases in forecasting-tools it may be worth double checking key components locally.
    So far our track record has been 1 mentionable bug per season (affecting forecasts for 1-2% of total questions)

    This bot is identical to SummerTemplateBot2026.

    The main entry point of this bot is `bot.forecast_on_tournament(tournament_id)` in the parent class.
    See the script at the bottom of the file for more details on how to run the bot.
    Ignoring the finer details, the general flow is:
    - Load questions from Metaculus
    - For each question
        - Execute run_research a number of times equal to research_reports_per_question
        - Execute respective run_forecast function `predictions_per_research_report * research_reports_per_question` times
        - Aggregate the predictions
        - Submit prediction (if publish_reports_to_metaculus is True)
    - Return a list of ForecastReport objects

    Alternatively, you can use the MetaculusClient to make a custom filter of questions to forecast on
    and forecast them with `bot.forecast_questions(questions)`

    Only the research and forecast functions need to be implemented in ForecastBot subclasses,
    though you may want to override other ForecastBot functions.
    In this example, you can change the prompts to be whatever you want since,
    structure_output uses an LLM to intelligently reformat the output into the needed structure.

    By default (i.e. 'tournament' mode), when you run this script, it will forecast on any open questions in the
    primary bot tournament and MiniBench. If you want to forecast on only one or the other, you can remove one
    of them from the 'tournament' mode code at the bottom of the file.

    You can experiment with what models work best with your bot by using the `llms` parameter when initializing the bot.
    You can initialize the bot with any number of models. For example,
    ```python
    my_bot = MyBot(
        ...
        llms={  # choose your model names or GeneralLlm llms here, otherwise defaults will be chosen for you
            "default": GeneralLlm(
                model="openrouter/openai/gpt-4o", # "anthropic/claude-sonnet-4-20250514", etc (see docs for litellm)
                temperature=0.3,
                timeout=40,
                allowed_tries=2,
            ),
            "summarizer": "openai/gpt-4o-mini",
            "researcher": "asknews/news-summaries",
            "parser": "openai/gpt-4o-mini",
        },
    )
    ```

    Then you can access the model in custom functions like this:
    ```python
    research_strategy = self.get_llm("researcher", "model_name")
    if research_strategy == "asknews/news-summaries":
        ...
    # OR
    summarizer = await self.get_llm("summarizer", "llm").invoke(prompt)
    # OR
    reasoning = await self.get_llm("default", "llm").invoke(prompt)
    ```

    If you end up having trouble with rate limits and want to try a more sophisticated rate limiter try:
    ```python
    from forecasting_tools import RefreshingBucketRateLimiter
    rate_limiter = RefreshingBucketRateLimiter(
        capacity=2,
        refresh_rate=1,
    ) # Allows 1 request per second on average with a burst of 2 requests initially. Set this as a class variable
    await self.rate_limiter.wait_till_able_to_acquire_resources(1) # 1 because it's consuming 1 request (use more if you are adding a token limit)
    ```
    Additionally OpenRouter has large rate limits immediately on account creation
    """

    _max_concurrent_questions = (
        1  # Set this to whatever works for your search-provider/ai-model rate limits
    )
    _concurrency_limiter = asyncio.Semaphore(_max_concurrent_questions)
    # One parse per forecast: with the free models, a second parse that
    # disagreed threw the whole forecast away, and it doubled the requests.
    _structure_output_validation_samples = 1

    async def forecast_questions(self, questions, return_exceptions=False):
        """Forecast one question at a time, the soonest-closing first.

        MiniBench opens ~10 questions at once, each closing 3 hours later. Run
        all together they overran OpenRouter's rate limit, and on Nov 30 two
        closed while still being worked on.
        """

        def closes(question):
            if question.close_time is None:
                return float("inf")
            return question.close_time.timestamp()

        reports = []
        for question in sorted(questions, key=closes):
            reports.extend(
                await super().forecast_questions([question], return_exceptions)
            )
        return reports

    ##################################### RESEARCH #####################################

    async def run_research(self, question: MetaculusQuestion) -> str:
        async with self._concurrency_limiter:
            research = ""
            researcher = self.get_llm("researcher")

            prompt = self._get_research_prompt(question, researcher)

            if isinstance(researcher, GeneralLlm):
                research = await researcher.invoke(prompt)
            elif (
                researcher == "asknews/news-summaries"
                or researcher == "asknews/deep-research/low-depth"
                or researcher == "asknews/deep-research/medium-depth"
                or researcher == "asknews/deep-research/high-depth"
            ):
                research = await AskNewsSearcher().call_preconfigured_version(
                    researcher, prompt
                )
            elif researcher.startswith("smart-searcher"):
                model_name = researcher.removeprefix("smart-searcher/")
                searcher = SmartSearcher(
                    model=model_name,
                    temperature=0,
                    num_searches_to_run=2,
                    num_sites_per_search=10,
                    use_advanced_filters=False,
                )
                research = await searcher.invoke(prompt)
            elif not researcher or researcher == "None" or researcher == "no_research":
                research = ""
            else:
                # A plain model can't browse, so give it free news headlines.
                # Falls back to the model's own knowledge if nothing is found.
                research = await free_news.research(
                    question,
                    PacedLlm(
                        model=researcher,
                        fallback_models=[
                            m for m in (STRONG_FREE_MODEL, *backup_free_models(), FREE_MODEL)
                            if m != researcher
                        ],
                        timeout=120,
                        allowed_tries=2,
                    ),
                    prompt,
                )
            logger.info(f"Found Research for URL {question.page_url}:\n{research}")
            return research

    @staticmethod
    def _get_research_prompt(
        question: MetaculusQuestion, researcher: str | GeneralLlm
    ) -> str:
        if GeneralLlm.to_model_name(researcher) == "asknews/news-summaries":
            return question.question_text

        prompt = clean_indents(
            f"""
            You are an assistant to a superforecaster.
            The superforecaster will give you a question they intend to forecast on.
            To be a great assistant, you generate a concise but detailed rundown of the most relevant news, including if the question would resolve Yes or No based on current information.
            You do not produce forecasts yourself.

            Question:
            {question.question_text}

            This question's outcome will be determined by the specific criteria below:
            {question.resolution_criteria}

            {question.fine_print}
            """
        )
        return prompt

    ##################################### BINARY QUESTIONS #####################################

    async def _run_forecast_on_binary(
        self, question: BinaryQuestion, research: str
    ) -> ReasonedPrediction[float]:
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Question background:
            {question.background_info}


            This question's outcome will be determined by the specific criteria below. These criteria have not yet been satisfied:
            {question.resolution_criteria}

            {question.fine_print}


            Your research assistant says:
            {research}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The status quo outcome if nothing changed.
            (c) A brief description of a scenario that results in a No outcome.
            (d) A brief description of a scenario that results in a Yes outcome.

            You write your rationale remembering that good forecasters put extra weight on the status quo outcome since the world changes slowly most of the time.
            With only days or weeks left, pending events usually take longer than announced: check exactly which steps must happen before the deadline (for example a final vote or a publication scheduled after it), and don't assume they all happen in time.
            For a market price or rate against a threshold, start from how far the current value is from the threshold compared with its usual moves over the time left. Markets have already priced in scheduled events, so a known catalyst alone is no reason to move far from that starting point.
            Avoid probabilities below 10% or above 90% when your own scenarios include a realistic path to the other outcome.
            {self._get_conditional_disclaimer_if_necessary(question)}

            The last thing you write is your final answer as: "Probability: ZZ%", 0-100
            """
        )

        return await self._binary_prompt_to_forecast(question, prompt)

    async def _binary_prompt_to_forecast(
        self,
        question: BinaryQuestion,
        prompt: str,
    ) -> ReasonedPrediction[float]:
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a probability forecast for a binary question.
            {self._create_resolved_question_parsing_message()}
            """
        )
        binary_prediction: BinaryPrediction = await structure_output(
            reasoning,
            BinaryPrediction,
            model=self.get_llm("parser", "llm"),
            num_validation_samples=self._structure_output_validation_samples,
            additional_instructions=parsing_instructions,
        )
        decimal_pred = max(0.01, min(0.99, binary_prediction.prediction_in_decimal))

        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {decimal_pred}."
        )
        return ReasonedPrediction(prediction_value=decimal_pred, reasoning=reasoning)

    ##################################### MULTIPLE CHOICE QUESTIONS #####################################

    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            The options are: {question.options}


            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}


            Your research assistant says:
            {research}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The status quo outcome if nothing changed.
            (c) A description of a scenario that results in an unexpected outcome.

            {self._get_conditional_disclaimer_if_necessary(question)}
            You write your rationale remembering that (1) good forecasters put extra weight on the status quo outcome since the world changes slowly most of the time, (2) good forecasters leave some moderate probability on most options to account for unexpected outcomes, and (3) official forecasts and base rates outweigh a single dramatic story, and with only days or weeks left pending events usually take longer than announced.

            The last thing you write is your final probabilities for the N options in this order {question.options} as:
            Option_A: Probability_A
            Option_B: Probability_B
            ...
            Option_N: Probability_N
            """
        )
        return await self._multiple_choice_prompt_to_forecast(question, prompt)

    async def _multiple_choice_prompt_to_forecast(
        self,
        question: MultipleChoiceQuestion,
        prompt: str,
    ) -> ReasonedPrediction[PredictedOptionList]:
        parsing_instructions = clean_indents(
            f"""
            Make sure that all option names are one of the following:
            {question.options}

            The text you are parsing may prepend these options with some variation of "Option" which you should remove if not part of the option names I just gave you.
            Additionally, you may sometimes need to parse a 0% probability. Please do not skip options with 0% but rather make it an entry in your final list with 0% probability.
            {self._create_resolved_question_parsing_message()}
            """
        )
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        predicted_option_list: PredictedOptionList = await structure_output(
            text_to_structure=reasoning,
            output_type=PredictedOptionList,
            model=self.get_llm("parser", "llm"),
            num_validation_samples=self._structure_output_validation_samples,
            additional_instructions=parsing_instructions,
        )

        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {predicted_option_list}."
        )
        return ReasonedPrediction(
            prediction_value=predicted_option_list, reasoning=reasoning
        )

    ##################################### NUMERIC QUESTIONS #####################################

    async def _run_forecast_on_numeric(
        self, question: NumericQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        upper_bound_message, lower_bound_message = (
            self._create_upper_and_lower_bound_messages(question)
        )
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}

            Units for answer: {question.unit_of_measure if question.unit_of_measure else "Not stated (please infer this)"}

            Your research assistant says:
            {research}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            {lower_bound_message}
            {upper_bound_message}

            Formatting Instructions:
            - Please notice the units requested and give your answer in these units (e.g. whether you represent a number as 1,000,000 or 1 million).
            - Never use scientific notation.
            - Always start with a smaller number (more negative if negative) and then increase from there. The value for percentile 10 should always be less than the value for percentile 20, and so on.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The outcome if nothing changed.
            (c) The outcome if the current trend continued.
            (d) The expectations of experts and markets.
            (e) A brief description of an unexpected scenario that results in a low outcome.
            (f) A brief description of an unexpected scenario that results in a high outcome.

            {self._get_conditional_disclaimer_if_necessary(question)}
            You remind yourself that good forecasters are calibrated: the real outcome should land outside your 10th-90th percentile range only about 1 time in 5, so make the range as wide as the evidence supports and no wider. Centre it on the outcome if nothing changed unless you have a specific reason to move it, and size it from how much this kind of value has actually moved over a similar span of time. A count or amount that can't be negative never goes below zero.

            The last thing you write is your final answer as:
            "
            Percentile 10: XX (lowest number value)
            Percentile 20: XX
            Percentile 40: XX
            Percentile 60: XX
            Percentile 80: XX
            Percentile 90: XX (highest number value)
            "
            """
        )
        return await self._numeric_prompt_to_forecast(question, prompt)

    async def _numeric_prompt_to_forecast(
        self,
        question: NumericQuestion,
        prompt: str,
    ) -> ReasonedPrediction[NumericDistribution]:
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a forecast distribution for a numeric question.
            - This text is trying to answer the numeric question: "{question.question_text}".
            {self._create_single_distribution_parsing_message(question)}
            {self._create_resolved_question_parsing_message()}
            - When parsing the text, please make sure to give the values (the ones assigned to percentiles) in terms of the correct units.
            - The units for the forecast are: {question.unit_of_measure}
            - Your work will be shown publicly with these units stated verbatim after the numbers your parse.
            - As an example, someone else guessed that the answer will be between {question.lower_bound} {question.unit_of_measure} and {question.upper_bound} {question.unit_of_measure}, so the numbers parsed from an answer like this would be verbatim "{question.lower_bound}" and "{question.upper_bound}".
            - If the answer doesn't give the answer in the correct units, you should parse it in the right units. For instance if the answer gives numbers as $500,000,000 and units are "B $" then you should parse the answer as 0.5 (since $500,000,000 is $0.5 billion).
            - If percentiles are not explicitly given (e.g. only a single value is given) please don't return a parsed output, but rather indicate that the answer is not explicitly given in the text.
            - Turn any values that are in scientific notation into regular numbers.
            """
        )
        percentile_list: list[Percentile] = await structure_output(
            reasoning,
            list[Percentile],
            model=self.get_llm("parser", "llm"),
            additional_instructions=parsing_instructions,
            num_validation_samples=self._structure_output_validation_samples,
        )
        prediction = NumericDistribution.from_question(percentile_list, question)
        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {prediction.declared_percentiles}."
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    ##################################### DATE QUESTIONS #####################################

    async def _run_forecast_on_date(
        self, question: DateQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        upper_bound_message, lower_bound_message = (
            self._create_upper_and_lower_bound_messages(question)
        )
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}

            Your research assistant says:
            {research}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            {lower_bound_message}
            {upper_bound_message}

            Formatting Instructions:
            - This is a date question, and as such, the answer must be expressed in terms of dates.
            - The dates must be written in the format of YYYY-MM-DD. If hours matter, please append the date with the hour in UTC and military time: YYYY-MM-DDTHH:MM:SSZ. No other formatting is allowed.
            - Always start with a lower date chronologically and then increase from there.
            - Do NOT forget this. The dates must be written in chronological order starting at the earliest time at percentile 10 and increasing from there.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The outcome if nothing changed.
            (c) The outcome if the current trend continued.
            (d) The expectations of experts and markets.
            (e) A brief description of an unexpected scenario that results in a low outcome.
            (f) A brief description of an unexpected scenario that results in a high outcome.

            {self._get_conditional_disclaimer_if_necessary(question)}
            You remind yourself that good forecasters are calibrated: the real date should land outside your 10th-90th percentile range only about 1 time in 5, so make the range as wide as the evidence supports and no wider. Pending events usually take longer than announced.

            The last thing you write is your final answer as:
            "
            Percentile 10: YYYY-MM-DD (oldest date)
            Percentile 20: YYYY-MM-DD
            Percentile 40: YYYY-MM-DD
            Percentile 60: YYYY-MM-DD
            Percentile 80: YYYY-MM-DD
            Percentile 90: YYYY-MM-DD (newest date)
            "
            """
        )
        forecast = await self._date_prompt_to_forecast(question, prompt)
        return forecast

    async def _date_prompt_to_forecast(
        self,
        question: DateQuestion,
        prompt: str,
    ) -> ReasonedPrediction[NumericDistribution]:
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a forecast distribution for a date question.
            - This text is trying to answer the question: "{question.question_text}".
            {self._create_single_distribution_parsing_message(question)}
            {self._create_resolved_question_parsing_message()}
            - As an example, someone else guessed that the answer will be between {question.lower_bound} and {question.upper_bound}, so the numbers parsed from an answer like this would be verbatim "{question.lower_bound}" and "{question.upper_bound}".
            - The output is given as dates/times please format it into a valid datetime parsable string. Assume midnight UTC if no hour is given.
            - If percentiles are not explicitly given (e.g. only a single value is given) please don't return a parsed output, but rather indicate that the answer is not explicitly given in the text.
            """
        )
        date_percentile_list: list[DatePercentile] = await structure_output(
            reasoning,
            list[DatePercentile],
            model=self.get_llm("parser", "llm"),
            additional_instructions=parsing_instructions,
            num_validation_samples=self._structure_output_validation_samples,
        )

        percentile_list = [
            Percentile(
                percentile=percentile.percentile,
                value=percentile.value.timestamp(),
            )
            for percentile in date_percentile_list
        ]
        prediction = NumericDistribution.from_question(percentile_list, question)
        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {prediction.declared_percentiles}."
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    def _create_resolved_question_parsing_message(self) -> str:
        return "- If the text concludes that the question has already resolved *in the past* (i.e. it treats the question as decided rather than something to forecast), please DO NOT return a parsed output, even if a final forecast is also given. Instead indicate that the answer is not explicitly given in the text.\n"

    def _create_single_distribution_parsing_message(
        self, question: NumericQuestion | DateQuestion
    ) -> str:
        message = (
            "- The text may contain multiple percentile distributions (e.g. forecasts for several related questions/entities, or intermediate drafts before a final answer). You must return exactly ONE distribution: the single final distribution that answers the question stated above.\n"
            "- Never merge or concatenate percentile lists that refer to different entities, options, or scenarios. Each percentile should appear at most once in your output.\n"
            "- If there are multiple final distributions and you cannot tell which one answers the question stated above, do not guess or combine them. Instead indicate that the answer is not explicitly given in the text."
        )
        if question.group_question_option is not None:
            message += (
                f'\n- This question is specifically about "{question.group_question_option}" (one subquestion within a group of related questions). '
                f'If the text gives distributions for multiple subjects, return only the distribution for "{question.group_question_option}".'
            )
        return message

    def _create_upper_and_lower_bound_messages(
        self, question: NumericQuestion | DateQuestion
    ) -> tuple[str, str]:
        if isinstance(question, NumericQuestion):
            if question.nominal_upper_bound is not None:
                upper_bound_number = question.nominal_upper_bound
            else:
                upper_bound_number = question.upper_bound
            if question.nominal_lower_bound is not None:
                lower_bound_number = question.nominal_lower_bound
            else:
                lower_bound_number = question.lower_bound
            unit_of_measure = question.unit_of_measure
        elif isinstance(question, DateQuestion):
            upper_bound_number = question.upper_bound.date().isoformat()
            lower_bound_number = question.lower_bound.date().isoformat()
            unit_of_measure = ""
        else:
            raise ValueError()

        if question.open_upper_bound:
            upper_bound_message = f"The question creator thinks the number is likely not higher than {upper_bound_number} {unit_of_measure}."
        else:
            upper_bound_message = f"The outcome can not be higher than {upper_bound_number} {unit_of_measure}."

        if question.open_lower_bound:
            lower_bound_message = f"The question creator thinks the number is likely not lower than {lower_bound_number} {unit_of_measure}."
        else:
            lower_bound_message = f"The outcome can not be lower than {lower_bound_number} {unit_of_measure}."
        return upper_bound_message, lower_bound_message

    ##################################### CONDITIONAL QUESTIONS #####################################

    async def _run_forecast_on_conditional(
        self, question: ConditionalQuestion, research: str
    ) -> ReasonedPrediction[ConditionalPrediction]:
        parent_info, full_research = await self._get_question_prediction_info(
            question.parent, research, "parent"
        )
        child_info, full_research = await self._get_question_prediction_info(
            question.child, research, "child"
        )
        yes_info, full_research = await self._get_question_prediction_info(
            question.question_yes, full_research, "yes"
        )
        no_info, full_research = await self._get_question_prediction_info(
            question.question_no, full_research, "no"
        )
        full_reasoning = clean_indents(
            f"""
            ## Parent Question Reasoning
            {parent_info.reasoning}
            ## Child Question Reasoning
            {child_info.reasoning}
            ## Yes Question Reasoning
            {yes_info.reasoning}
            ## No Question Reasoning
            {no_info.reasoning}
        """
        )
        full_prediction = ConditionalPrediction(
            parent=parent_info.prediction_value,  # type: ignore
            child=child_info.prediction_value,  # type: ignore
            prediction_yes=yes_info.prediction_value,  # type: ignore
            prediction_no=no_info.prediction_value,  # type: ignore
        )
        return ReasonedPrediction(
            reasoning=full_reasoning, prediction_value=full_prediction
        )

    async def _get_question_prediction_info(
        self, question: MetaculusQuestion, research: str, question_type: str
    ) -> tuple[ReasonedPrediction[PredictionTypes | PredictionAffirmed], str]:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        previous_forecasts = question.previous_forecasts
        if (
            question_type in ["parent", "child"]
            and previous_forecasts
            and question_type not in self.force_reforecast_in_conditional
        ):
            # TODO: add option to not affirm current parent/child forecasts, create new forecast
            previous_forecast = previous_forecasts[-1]
            current_utc_time = datetime.now(timezone.utc)
            if (
                previous_forecast.timestamp_end is None
                or previous_forecast.timestamp_end > current_utc_time
            ):
                pretty_value = DataOrganizer.get_readable_prediction(previous_forecast)  # type: ignore
                prediction = ReasonedPrediction(
                    prediction_value=PredictionAffirmed(),
                    reasoning=f"Already existing forecast reaffirmed at {pretty_value}.",
                )
                return (prediction, research)  # type: ignore
        info = await self._make_prediction(question, research)
        full_research = self._add_reasoning_to_research(research, info, question_type)
        return info, full_research  # type: ignore

    def _add_reasoning_to_research(
        self,
        research: str,
        reasoning: ReasonedPrediction[PredictionTypes],
        question_type: str,
    ) -> str:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        question_type = question_type.title()
        return clean_indents(
            f"""
            {research}
            ---
            ## {question_type} Question Information
            You have previously forecasted the {question_type} Question to the value: {DataOrganizer.get_readable_prediction(reasoning.prediction_value)}
            This is relevant information for your current forecast, but it is NOT your current forecast, but previous forecasting information that is relevant to your current forecast.
            The reasoning for the {question_type} Question was as such:
            ```
            {reasoning.reasoning}
            ```
            This is absolutely essential: do NOT use this reasoning to re-forecast the {question_type} question.
            """
        )

    def _get_conditional_disclaimer_if_necessary(
        self, question: MetaculusQuestion
    ) -> str:
        if question.conditional_type not in ["yes", "no"]:
            return ""
        return clean_indents(
            """
            As you are given a conditional question with a parent and child, you are to only forecast the **CHILD** question, given the parent question's resolution.
            You never re-forecast the parent question under any circumstances, but you use probabilistic reasoning, strongly considering the parent question's resolution, to forecast the child question.
            """
        )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    parser = argparse.ArgumentParser(description="Run the template forecasting bot")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["tournament", "metaculus_cup", "test_questions"],
        default="tournament",
        help="What to forecast on (default: tournament)",
    )
    args = parser.parse_args()
    run_mode: Literal["tournament", "metaculus_cup", "test_questions"] = args.mode

    check_environment(strict=True)
    publish_to_metaculus = True
    print_startup_banner(run_mode, will_publish=publish_to_metaculus)

    # Configure the bot. Every model slot uses OpenRouter's free-model router
    # ("openrouter/free"), so runs cost nothing per token. The account has
    # bought credits once, which lifts the free-request cap to 1,000 a day;
    # five forecasts per question (the median is posted) is roughly 15
    # requests per question, well inside that. PacedLlm keeps it under the
    # 20-a-minute limit.
    # Removing the `llms=` block makes forecasting-tools fall back to paid models.
    template_bot = FallTemplateBot2026(
        research_reports_per_question=1,
        # 3 forecasts per question (median taken) rather than 5: Gemini's
        # 20 free requests a day then cover about 6 questions instead of 4,
        # which matters more than 2 extra samples of the same model.
        predictions_per_research_report=3,
        # One readable forecast is enough to post. The default (half of them)
        # threw away q47337 on Dec 14 when 2 of its 3 replies couldn't be
        # parsed, so it got no forecast at all.
        required_successful_predictions=0.3,
        use_research_summary_to_forecast=False,
        publish_reports_to_metaculus=publish_to_metaculus,
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=True,
        extra_metadata_in_explanation=True,
        llms=free_model_llms(),
    )

    # Per-mode tournament URL shown in the summary banner footer. These
    # piggyback on the forecasting_tools SDK constants and need updating
    # whenever those rotate seasons.
    TOURNAMENT_URLS = {
        "tournament": "https://www.metaculus.com/tournament/fall-futureeval-2026/",
        "metaculus_cup": "https://www.metaculus.com/tournament/metaculus-cup-fall-2026/",
        "test_questions": "https://www.metaculus.com/tournament/bot-testing-area/",
    }

    # Dispatch on mode. Each branch produces a list of ForecastReport (or
    # exceptions, since return_exceptions=True) which then flows into the
    # summary printers below.
    client = MetaculusClient()
    if run_mode == "tournament":
        # The seasonal tournament changes three times a year. Rather than wait
        # for a library update, try last, this and next season by Metaculus's
        # slug pattern ("fall-futureeval-2026"), so a new season is picked up
        # on its first day. A season that doesn't exist yet just errors and is
        # skipped. MiniBench keeps the same slug all year.
        forecast_reports = []
        for tournament in seasonal_tournament_slugs(datetime.now(timezone.utc)) + [
            client.CURRENT_MINIBENCH_ID
        ]:
            try:
                forecast_reports += asyncio.run(
                    template_bot.forecast_on_tournament(
                        tournament, return_exceptions=True
                    )
                )
            except Exception as e:  # noqa: BLE001 - e.g. a season not created yet
                logger.info(f"Skipping tournament {tournament}: {type(e).__name__}")
    elif run_mode == "metaculus_cup":
        # The Metaculus Cup may be uninitialized near the start of a season
        # (Jan/May/Sep). MetaculusClient.ACX_2025_TOURNAMENT = 32564 and
        # MetaculusClient.AI_2027_TOURNAMENT_ID = "ai-2027" are also valid
        # targets here.
        template_bot.skip_previously_forecasted_questions = False
        forecast_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                client.CURRENT_METACULUS_CUP_ID, return_exceptions=True
            )
        )
    elif run_mode == "test_questions":
        # The bot-testing-area tournament contains all question types and is
        # the recommended target for smoke-testing your bot.
        # https://www.metaculus.com/tournament/bot-testing-area/
        template_bot.skip_previously_forecasted_questions = False
        forecast_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                "bot-testing-area", return_exceptions=True
            )
        )

    template_bot.log_report_summary(forecast_reports, raise_errors=False)
    print_run_summary_banner(
        forecast_reports,
        will_publish=publish_to_metaculus,
        tournament_url=TOURNAMENT_URLS.get(run_mode),
    )
    # Fail the run (which makes healthchecks.io email Mohammed) only when most
    # questions failed, a sign something is broken. One question whose model
    # replies couldn't be read isn't worth an alert email.
    failed = [r for r in forecast_reports if isinstance(r, BaseException)]
    if failed and len(failed) * 2 > len(forecast_reports):
        raise SystemExit(f"{len(failed)} of {len(forecast_reports)} questions failed")
