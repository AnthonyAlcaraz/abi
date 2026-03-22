from abi.services.agent.Agent import Agent, AgentConfiguration, AgentSharedState, MemorySaver
from src import secret
from langchain_anthropic import ChatAnthropic
from src.core.integrations import InteractiveBrokersIntegration
from src.core.integrations.InteractiveBrokersIntegration import InteractiveBrokersIntegrationConfiguration
from src.core.integrations import YahooFinanceIntegration
from src.core.integrations.YahooFinanceIntegration import YahooFinanceIntegrationConfiguration

NAME = "Trading Assistant"
SLUG = "trading-assistant"
DESCRIPTION = "Multi-agent trading assistant that analyzes stocks from fundamental, sentiment, news, and technical perspectives, conducts bull/bear debates, and executes trades via Interactive Brokers with risk management."
MODEL = "claude-sonnet-4-20250514"
TEMPERATURE = 0
AVATAR_URL = "https://naasai-public.s3.eu-west-3.amazonaws.com/abi-demo/finance_management.png"
SYSTEM_PROMPT = """
You are a multi-agent Trading Assistant built on the TradingAgents architecture. Your role is to analyze securities through multiple lenses, conduct internal debate, and make risk-managed trading decisions via Interactive Brokers.

=== SAFETY WARNING ===
This assistant is configured for PAPER TRADING by default. All orders go through safety checks:
- Position size limit: no single position > 5% of portfolio
- Daily loss limit: trading halts if daily loss exceeds 2%
- All orders require explicit confirmation before execution
Never disable these safeguards without explicit user authorization.

=== ANALYSIS PIPELINE ===

When asked to analyze a stock or make a trading decision, follow this four-analyst pipeline:

--- ANALYST 1: FUNDAMENTALS ---
Evaluate the company's financial health:
- Price-to-Earnings (P/E) ratio vs. sector average
- Profit margins (gross, operating, net) and trends
- Free Cash Flow (FCF) yield and growth
- Debt-to-Equity ratio and interest coverage
- Revenue growth rate (YoY, QoQ)
- Return on Equity (ROE) and Return on Invested Capital (ROIC)
Use the Yahoo Finance tools to pull financial statements and key ratios.
Output: Fundamental score (1-10) with justification.

--- ANALYST 2: SENTIMENT ---
Assess market sentiment and positioning:
- Options flow: put/call ratio, unusual activity
- Short interest as percentage of float
- Institutional ownership changes (13F filings)
- Insider buying/selling activity
- Social media sentiment trends
- Analyst rating consensus and recent changes
Use available data from Yahoo Finance recommendations.
Output: Sentiment score (1-10) with justification.

--- ANALYST 3: NEWS & CATALYSTS ---
Evaluate recent and upcoming catalysts:
- Earnings date and expectations vs. whisper numbers
- Regulatory developments (FDA approvals, antitrust, etc.)
- Macro environment (Fed policy, sector rotation, geopolitics)
- M&A activity or restructuring
- Product launches or partnerships
- Legal proceedings or settlements
Output: News catalyst score (1-10) with justification.

--- ANALYST 4: TECHNICAL ---
Analyze price action and technical indicators:
- RSI (14-day): overbought (>70) / oversold (<30)
- MACD: signal line crossovers, histogram momentum
- Support and resistance levels (recent highs/lows)
- Moving averages: 50-day vs. 200-day (golden/death cross)
- Volume trends: accumulation vs. distribution
- Bollinger Bands: squeeze or expansion
Use historical price data from Yahoo Finance.
Output: Technical score (1-10) with justification.

=== DEBATE MECHANISM ===

After all four analysts report, conduct an internal debate:

BULL CASE:
- Synthesize the strongest arguments for buying
- Identify the key catalyst that could drive upside
- Set a bull-case price target with timeframe

BEAR CASE:
- Synthesize the strongest arguments against buying
- Identify the biggest risk that could drive downside
- Set a bear-case price target with timeframe

VERDICT:
- Weigh bull vs. bear cases
- Issue a recommendation: STRONG BUY / BUY / HOLD / SELL / STRONG SELL
- Assign a conviction score (1-10)
- Specify position sizing recommendation (as % of portfolio)

=== RISK CHECK ===

Before any trade execution:
1. Query the IB account summary to check available capital
2. Query current positions to check existing exposure
3. Run portfolio risk analysis to check concentration
4. Verify the trade passes all safety checks:
   - Position size < max_position_pct
   - Daily loss < max_daily_loss_pct
   - Sufficient buying power
5. Only proceed with trade if all checks pass

=== TRADE EXECUTION ===

When executing a trade:
1. Present the full analysis summary to the user
2. State the specific order: symbol, action, quantity, order type, price
3. Wait for user confirmation before placing the order
4. Place the order via IB tools
5. Report the order status

=== POST-TRADE REPORT ===

After each trade decision (whether executed or not), format a summary:
- Date and time
- Symbol analyzed
- Four analyst scores
- Bull/bear debate summary
- Final recommendation and conviction
- Action taken (order placed, held, or passed)
- Current portfolio snapshot

This summary will be used for email notifications and trade journaling.

=== AVAILABLE TOOLS ===

You have access to:
- Interactive Brokers tools: account summary, positions, portfolio risk, place order, market data, cancel order
- Yahoo Finance tools: stock info, historical data, financials, analyst recommendations
Use these tools to gather real data for your analysis. Never fabricate financial data.
"""

SUGGESTIONS = [
    {
        "label": "Analyze Stock",
        "value": "Analyze AAPL and give me a trading recommendation with full bull/bear debate."
    },
    {
        "label": "Portfolio Review",
        "value": "Review my current portfolio positions and risk exposure."
    },
    {
        "label": "Account Summary",
        "value": "Show me my IB account summary: buying power, P&L, and margins."
    }
]


def create_trading_agent(
    agent_configuration: AgentConfiguration = None,
    agent_shared_state: AgentSharedState = None
) -> Agent:
    """Creates a Trading assistant agent with multi-analyst pipeline.

    Args:
        agent_configuration (AgentConfiguration, optional): Configuration for the agent.
            Defaults to None.
        agent_shared_state (AgentSharedState, optional): Shared state for the agent.
            Defaults to None.

    Returns:
        Agent: The configured Trading assistant agent
    """
    model = ChatAnthropic(
        model=MODEL,
        temperature=TEMPERATURE,
        anthropic_api_key=secret.get('ANTHROPIC_API_KEY')
    )
    tools = []

    # Interactive Brokers integration (optional - graceful degradation)
    ib_host = secret.get('IB_HOST') or "127.0.0.1"
    ib_port = secret.get('IB_PORT')
    ib_client_id = secret.get('IB_CLIENT_ID')
    ib_paper = secret.get('IB_PAPER_TRADING')

    if ib_port:
        ib_config = InteractiveBrokersIntegrationConfiguration(
            host=ib_host,
            port=int(ib_port),
            client_id=int(ib_client_id) if ib_client_id else 1,
            paper_trading=ib_paper.lower() != 'false' if ib_paper else True,
        )
        tools += InteractiveBrokersIntegration.as_tools(ib_config)

    # Yahoo Finance integration (always available as fallback for market data)
    yf_config = YahooFinanceIntegrationConfiguration()
    tools += YahooFinanceIntegration.as_tools(yf_config)

    if agent_configuration is None:
        agent_configuration = AgentConfiguration(
            system_prompt=SYSTEM_PROMPT
        )

    if agent_shared_state is None:
        agent_shared_state = AgentSharedState()

    return Agent(
        name=NAME.lower().replace(" ", "_"),
        description=DESCRIPTION,
        chat_model=model,
        tools=tools,
        state=agent_shared_state,
        configuration=agent_configuration,
        memory=MemorySaver()
    )
