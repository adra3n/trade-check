from langchain_core.messages import HumanMessage, RemoveMessage

# Import tools from separate utility files
from tradingagents.agents.utils.core_stock_tools import (
    get_stock_data
)
from tradingagents.agents.utils.technical_indicators_tools import (
    get_indicators
)
from tradingagents.agents.utils.fundamental_data_tools import (
    get_fundamentals,
    get_balance_sheet,
    get_cashflow,
    get_income_statement
)
from tradingagents.agents.utils.news_data_tools import (
    get_news,
    get_insider_transactions,
    get_global_news
)


def get_language_instruction() -> str:
    """Return a prompt instruction for the configured output language.

    Returns empty string when English (default), so no extra tokens are used.
    Applied to BOTH user-facing reports (analysts, PM) and internal debate
    (researchers, RM, trader, risk committee). Modern multilingual LLMs
    (Qwen3, Gemma 4, GPT-5+, Claude 4+) handle non-English reasoning well
    enough that a fully translated transcript is more valuable to the end
    user than a marginal reasoning-quality gain from English-only debate.

    The instruction is deliberately strong because LLMs otherwise drift
    back into English mid-paragraph (especially for technical finance
    terms). We require:
      - the whole response in the target language, including headers/bullets
      - established finance terms in the target language's convention
      - the original English term in parentheses after each technical term
        (so a Turkish reader who's read English research desks recognises it)
    """
    from tradingagents.dataflows.config import get_config
    lang = get_config().get("output_language", "English")
    if lang.strip().lower() == "english":
        return ""
    return (
        f"\n\nLANGUAGE REQUIREMENT (mandatory): Write your ENTIRE response in {lang}. "
        f"Every sentence, including section headers, bullet points, and table cells, "
        f"must be in {lang}. Do NOT slip back into English mid-paragraph. "
        f"Use established {lang} financial terminology. "
        f"For technical finance terms (e.g. 'overweight', 'bullish', 'long', 'short', "
        f"'stop-loss'), give the {lang} term followed by the English original in "
        f"parentheses on first use — e.g. for Turkish: 'Aşırı Ağırlık (Overweight)', "
        f"'yükselişte (bullish)', 'uzun pozisyon (long)'. Ticker symbols, "
        f"company names, and numeric data stay as-is."
    )


def build_instrument_context(ticker: str, asset_type: str = "stock") -> str:
    """Describe the exact instrument so agents preserve exchange-qualified tickers."""
    instrument_label = "asset" if asset_type == "crypto" else "instrument"
    extra_hint = (
        " Treat it as a crypto asset rather than a company, and do not assume company fundamentals are available."
        if asset_type == "crypto"
        else ""
    )
    return (
        f"The {instrument_label} to analyze is `{ticker}`. "
        "Use this exact ticker in every tool call, report, and recommendation, "
        "preserving any exchange suffix (e.g. `.TO`, `.L`, `.HK`, `.T`, `-USD`)."
        + extra_hint
    )

def create_msg_delete():
    def delete_messages(state):
        """Clear messages and add placeholder for Anthropic compatibility"""
        messages = state["messages"]

        # Remove all messages
        removal_operations = [RemoveMessage(id=m.id) for m in messages]

        # Add a minimal placeholder message
        placeholder = HumanMessage(content="Continue")

        return {"messages": removal_operations + [placeholder]}

    return delete_messages


        
