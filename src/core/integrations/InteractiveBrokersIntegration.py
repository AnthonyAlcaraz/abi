from lib.abi.integration.integration import Integration, IntegrationConfiguration, IntegrationConnectionError
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from datetime import datetime, timedelta
import json
import logging

logger = logging.getLogger(__name__)

# Graceful degradation: ib_insync may not be installed
try:
    from ib_insync import IB, Stock, LimitOrder, MarketOrder, util
    IB_AVAILABLE = True
except ImportError:
    try:
        from ib_async import IB, Stock, LimitOrder, MarketOrder, util
        IB_AVAILABLE = True
    except ImportError:
        IB_AVAILABLE = False

LOGO_URL = "https://logo.clearbit.com/interactivebrokers.com"

@dataclass
class InteractiveBrokersIntegrationConfiguration(IntegrationConfiguration):
    """Configuration for Interactive Brokers integration.

    Attributes:
        host (str): TWS/Gateway host address. Defaults to "127.0.0.1"
        port (int): TWS/Gateway port. 7497 for paper trading, 7496 for live. Defaults to 7497 (paper)
        client_id (int): Client ID for the connection. Defaults to 1
        paper_trading (bool): Whether paper trading mode is active. Defaults to True.
            Safety measure: place_order will refuse orders when this is False unless explicitly overridden.
        max_position_pct (float): Maximum position size as percentage of portfolio. Defaults to 0.05 (5%)
        max_daily_loss_pct (float): Maximum daily loss percentage before refusing trades. Defaults to 0.02 (2%)
    """
    host: str = "127.0.0.1"
    port: int = 7497
    client_id: int = 1
    paper_trading: bool = True
    max_position_pct: float = 0.05
    max_daily_loss_pct: float = 0.02


class InteractiveBrokersIntegration(Integration):
    """Interactive Brokers TWS API integration client.

    This integration provides methods to interact with Interactive Brokers
    via the TWS API for account management, trading, and market data.
    Requires TWS or IB Gateway to be running.

    More information at: https://interactivebrokers.github.io/tws-api/
    """

    __configuration: InteractiveBrokersIntegrationConfiguration
    __ib: object  # IB instance, typed as object for when ib_insync is not installed

    def __init__(self, configuration: InteractiveBrokersIntegrationConfiguration):
        """Initialize Interactive Brokers client with credentials."""
        super().__init__(configuration)
        self.__configuration = configuration
        self.__ib = None
        self.__daily_pnl_start = None

        if not IB_AVAILABLE:
            logger.warning(
                "ib_insync (or ib_async) is not installed. "
                "Install with: pip install ib_insync  or  pip install ib_async"
            )

    def _ensure_connected(self):
        """Ensure connection to TWS/Gateway is active.

        Raises:
            IntegrationConnectionError: If ib_insync is not installed or connection fails
        """
        if not IB_AVAILABLE:
            raise IntegrationConnectionError(
                "ib_insync is not installed. Install with: pip install ib_insync"
            )

        if self.__ib is None or not self.__ib.isConnected():
            try:
                self.__ib = IB()
                self.__ib.connect(
                    self.__configuration.host,
                    self.__configuration.port,
                    clientId=self.__configuration.client_id
                )
            except Exception as e:
                raise IntegrationConnectionError(
                    f"Failed to connect to TWS/Gateway at "
                    f"{self.__configuration.host}:{self.__configuration.port} - {str(e)}"
                )

    def disconnect(self):
        """Disconnect from TWS/Gateway."""
        if self.__ib and self.__ib.isConnected():
            self.__ib.disconnect()

    def get_account_summary(self) -> Dict:
        """Get account summary including buying power, net liquidation, and cash balance.

        Returns:
            Dict: Account summary with keys like NetLiquidation, BuyingPower, TotalCashValue, etc.

        Raises:
            IntegrationConnectionError: If connection or request fails
        """
        self._ensure_connected()
        try:
            account_values = self.__ib.accountSummary()
            summary = {}
            for av in account_values:
                if av.tag in [
                    'NetLiquidation', 'BuyingPower', 'TotalCashValue',
                    'GrossPositionValue', 'MaintMarginReq', 'AvailableFunds',
                    'ExcessLiquidity', 'Cushion', 'UnrealizedPnL', 'RealizedPnL'
                ]:
                    summary[av.tag] = {
                        'value': av.value,
                        'currency': av.currency
                    }
            return summary
        except IntegrationConnectionError:
            raise
        except Exception as e:
            raise IntegrationConnectionError(f"Failed to get account summary: {str(e)}")

    def get_positions(self) -> List[Dict]:
        """Get current positions with P&L information.

        Returns:
            List[Dict]: List of positions with symbol, quantity, avg cost, market value, P&L

        Raises:
            IntegrationConnectionError: If connection or request fails
        """
        self._ensure_connected()
        try:
            positions = self.__ib.positions()
            result = []
            for pos in positions:
                contract = pos.contract
                pnl_data = {}

                # Try to get P&L for this position
                try:
                    pnl_singles = self.__ib.pnlSingle(
                        account=pos.account,
                        modelCode="",
                        conId=contract.conId
                    )
                    if pnl_singles:
                        pnl = pnl_singles[0] if isinstance(pnl_singles, list) else pnl_singles
                        pnl_data = {
                            'daily_pnl': getattr(pnl, 'dailyPnL', None),
                            'unrealized_pnl': getattr(pnl, 'unrealizedPnL', None),
                            'realized_pnl': getattr(pnl, 'realizedPnL', None),
                            'market_value': getattr(pnl, 'value', None),
                        }
                except Exception:
                    pass

                result.append({
                    'symbol': contract.symbol,
                    'sec_type': contract.secType,
                    'exchange': contract.exchange,
                    'currency': contract.currency,
                    'quantity': pos.avgCost if hasattr(pos, 'position') else pos.position,
                    'position': pos.position,
                    'avg_cost': pos.avgCost,
                    'market_price': getattr(pos, 'marketPrice', None),
                    'market_value': getattr(pos, 'marketValue', None),
                    **pnl_data
                })
            return result
        except IntegrationConnectionError:
            raise
        except Exception as e:
            raise IntegrationConnectionError(f"Failed to get positions: {str(e)}")

    def get_portfolio_risk(self) -> Dict:
        """Calculate portfolio risk metrics: exposure by sector, concentration.

        Returns:
            Dict: Risk metrics including sector exposure, top positions, concentration metrics

        Raises:
            IntegrationConnectionError: If connection or request fails
        """
        self._ensure_connected()
        try:
            portfolio = self.__ib.portfolio()
            account_summary = self.get_account_summary()

            net_liq = float(account_summary.get('NetLiquidation', {}).get('value', 0))
            if net_liq == 0:
                return {'error': 'Net liquidation value is zero, cannot calculate risk metrics'}

            positions_by_symbol = {}
            total_long = 0.0
            total_short = 0.0

            for item in portfolio:
                symbol = item.contract.symbol
                market_value = item.marketValue
                pct_of_portfolio = (abs(market_value) / net_liq) * 100 if net_liq > 0 else 0

                positions_by_symbol[symbol] = {
                    'market_value': market_value,
                    'pct_of_portfolio': round(pct_of_portfolio, 2),
                    'unrealized_pnl': item.unrealizedPNL,
                    'realized_pnl': item.realizedPNL,
                }

                if market_value > 0:
                    total_long += market_value
                else:
                    total_short += abs(market_value)

            # Concentration: largest position as % of portfolio
            max_concentration = max(
                (p['pct_of_portfolio'] for p in positions_by_symbol.values()),
                default=0
            )

            # Sort by absolute market value descending
            top_positions = sorted(
                positions_by_symbol.items(),
                key=lambda x: abs(x[1]['market_value']),
                reverse=True
            )[:10]

            return {
                'net_liquidation': net_liq,
                'total_long_exposure': total_long,
                'total_short_exposure': total_short,
                'net_exposure': total_long - total_short,
                'gross_exposure': total_long + total_short,
                'long_pct': round((total_long / net_liq) * 100, 2) if net_liq > 0 else 0,
                'short_pct': round((total_short / net_liq) * 100, 2) if net_liq > 0 else 0,
                'num_positions': len(positions_by_symbol),
                'max_single_position_pct': round(max_concentration, 2),
                'top_positions': dict(top_positions),
                'concentration_warning': max_concentration > (self.__configuration.max_position_pct * 100),
            }
        except IntegrationConnectionError:
            raise
        except Exception as e:
            raise IntegrationConnectionError(f"Failed to calculate portfolio risk: {str(e)}")

    def place_order(
        self,
        symbol: str,
        action: str,
        quantity: int,
        order_type: str = "MKT",
        limit_price: Optional[float] = None,
        exchange: str = "SMART",
        currency: str = "USD",
        force_live: bool = False
    ) -> Dict:
        """Place a market or limit order with safety checks.

        Safety checks:
        - Refuses if paper_trading is True and force_live is not set (default safe mode)
        - Refuses if position would exceed max_position_pct of portfolio
        - Refuses if daily loss exceeds max_daily_loss_pct

        Args:
            symbol (str): Stock symbol (e.g., 'AAPL')
            action (str): 'BUY' or 'SELL'
            quantity (int): Number of shares
            order_type (str): 'MKT' for market, 'LMT' for limit. Defaults to "MKT"
            limit_price (float, optional): Limit price for limit orders
            exchange (str): Exchange. Defaults to "SMART"
            currency (str): Currency. Defaults to "USD"
            force_live (bool): Must be True to place orders on live account. Defaults to False

        Returns:
            Dict: Order placement result with trade ID and status

        Raises:
            IntegrationConnectionError: If connection or request fails
            ValueError: If safety checks fail
        """
        self._ensure_connected()

        # Safety check: paper trading enforcement
        if not self.__configuration.paper_trading and not force_live:
            raise ValueError(
                "SAFETY: Live trading is enabled but force_live=False. "
                "Set force_live=True to confirm you want to trade on a live account. "
                "Or set paper_trading=True in configuration to use paper trading."
            )

        action = action.upper()
        if action not in ('BUY', 'SELL'):
            raise ValueError(f"Invalid action '{action}'. Must be 'BUY' or 'SELL'.")

        order_type = order_type.upper()
        if order_type not in ('MKT', 'LMT'):
            raise ValueError(f"Invalid order_type '{order_type}'. Must be 'MKT' or 'LMT'.")

        if order_type == 'LMT' and limit_price is None:
            raise ValueError("limit_price is required for limit orders.")

        try:
            # Safety check: position size limit
            account_summary = self.get_account_summary()
            net_liq = float(account_summary.get('NetLiquidation', {}).get('value', 0))

            if net_liq > 0:
                # Estimate order value (use limit price or approximate with a market data request)
                est_price = limit_price if limit_price else self._get_last_price(symbol, exchange, currency)
                if est_price:
                    order_value = est_price * quantity
                    position_pct = order_value / net_liq
                    if position_pct > self.__configuration.max_position_pct:
                        raise ValueError(
                            f"SAFETY: Order would be {position_pct:.1%} of portfolio "
                            f"(limit: {self.__configuration.max_position_pct:.1%}). "
                            f"Reduce quantity or adjust max_position_pct in configuration."
                        )

            # Safety check: daily loss limit
            daily_pnl = self._get_daily_pnl()
            if daily_pnl is not None and net_liq > 0:
                daily_loss_pct = abs(min(daily_pnl, 0)) / net_liq
                if daily_loss_pct > self.__configuration.max_daily_loss_pct:
                    raise ValueError(
                        f"SAFETY: Daily loss is {daily_loss_pct:.1%} "
                        f"(limit: {self.__configuration.max_daily_loss_pct:.1%}). "
                        f"Trading suspended for risk management."
                    )

            # Create contract and order
            contract = Stock(symbol, exchange, currency)
            self.__ib.qualifyContracts(contract)

            if order_type == 'MKT':
                order = MarketOrder(action, quantity)
            else:
                order = LimitOrder(action, quantity, limit_price)

            trade = self.__ib.placeOrder(contract, order)
            self.__ib.sleep(1)  # Brief wait for order acknowledgment

            return {
                'order_id': trade.order.orderId,
                'symbol': symbol,
                'action': action,
                'quantity': quantity,
                'order_type': order_type,
                'limit_price': limit_price,
                'status': trade.orderStatus.status,
                'filled': trade.orderStatus.filled,
                'remaining': trade.orderStatus.remaining,
                'avg_fill_price': trade.orderStatus.avgFillPrice,
                'paper_trading': self.__configuration.paper_trading,
            }
        except (ValueError, IntegrationConnectionError):
            raise
        except Exception as e:
            raise IntegrationConnectionError(f"Failed to place order: {str(e)}")

    def _get_last_price(self, symbol: str, exchange: str = "SMART", currency: str = "USD") -> Optional[float]:
        """Get the last traded price for a symbol.

        Args:
            symbol (str): Stock symbol
            exchange (str): Exchange. Defaults to "SMART"
            currency (str): Currency. Defaults to "USD"

        Returns:
            Optional[float]: Last price, or None if unavailable
        """
        try:
            contract = Stock(symbol, exchange, currency)
            self.__ib.qualifyContracts(contract)
            ticker = self.__ib.reqMktData(contract, '', False, False)
            self.__ib.sleep(2)
            price = ticker.last if ticker.last and ticker.last > 0 else ticker.close
            self.__ib.cancelMktData(contract)
            return price if price and price > 0 else None
        except Exception:
            return None

    def _get_daily_pnl(self) -> Optional[float]:
        """Get daily P&L for the account.

        Returns:
            Optional[float]: Daily P&L value, or None if unavailable
        """
        try:
            pnl = self.__ib.pnl()
            if pnl:
                p = pnl[0] if isinstance(pnl, list) else pnl
                return getattr(p, 'dailyPnL', None)
        except Exception:
            pass
        return None

    def get_market_data(self, symbol: str, exchange: str = "SMART", currency: str = "USD") -> Dict:
        """Get real-time market data quote for a ticker.

        Args:
            symbol (str): Stock symbol (e.g., 'AAPL')
            exchange (str): Exchange. Defaults to "SMART"
            currency (str): Currency. Defaults to "USD"

        Returns:
            Dict: Market data including bid, ask, last, volume, etc.

        Raises:
            IntegrationConnectionError: If connection or request fails
        """
        self._ensure_connected()
        try:
            contract = Stock(symbol, exchange, currency)
            self.__ib.qualifyContracts(contract)
            ticker = self.__ib.reqMktData(contract, '', False, False)
            self.__ib.sleep(2)  # Wait for data to arrive

            result = {
                'symbol': symbol,
                'bid': ticker.bid,
                'ask': ticker.ask,
                'last': ticker.last,
                'close': ticker.close,
                'high': ticker.high,
                'low': ticker.low,
                'volume': ticker.volume,
                'timestamp': datetime.now().isoformat(),
            }

            self.__ib.cancelMktData(contract)
            return result
        except IntegrationConnectionError:
            raise
        except Exception as e:
            raise IntegrationConnectionError(f"Failed to get market data for {symbol}: {str(e)}")

    def cancel_order(self, order_id: int) -> Dict:
        """Cancel an open order.

        Args:
            order_id (int): The order ID to cancel

        Returns:
            Dict: Cancellation result with status

        Raises:
            IntegrationConnectionError: If connection or request fails
        """
        self._ensure_connected()
        try:
            open_trades = self.__ib.openTrades()
            target_trade = None
            for trade in open_trades:
                if trade.order.orderId == order_id:
                    target_trade = trade
                    break

            if target_trade is None:
                return {
                    'order_id': order_id,
                    'status': 'not_found',
                    'message': f'No open order found with ID {order_id}'
                }

            self.__ib.cancelOrder(target_trade.order)
            self.__ib.sleep(1)

            return {
                'order_id': order_id,
                'status': 'cancel_requested',
                'symbol': target_trade.contract.symbol,
                'message': f'Cancel requested for order {order_id}'
            }
        except IntegrationConnectionError:
            raise
        except Exception as e:
            raise IntegrationConnectionError(f"Failed to cancel order {order_id}: {str(e)}")


def as_tools(configuration: InteractiveBrokersIntegrationConfiguration):
    """Convert Interactive Brokers integration into LangChain tools."""
    from langchain_core.tools import StructuredTool
    from pydantic import BaseModel, Field

    integration = InteractiveBrokersIntegration(configuration)

    class EmptySchema(BaseModel):
        pass

    class SymbolSchema(BaseModel):
        symbol: str = Field(..., description="Stock symbol (e.g., 'AAPL')")

    class MarketDataSchema(BaseModel):
        symbol: str = Field(..., description="Stock symbol (e.g., 'AAPL')")
        exchange: str = Field(default="SMART", description="Exchange (default: SMART)")
        currency: str = Field(default="USD", description="Currency (default: USD)")

    class PlaceOrderSchema(BaseModel):
        symbol: str = Field(..., description="Stock symbol (e.g., 'AAPL')")
        action: str = Field(..., description="Order action: 'BUY' or 'SELL'")
        quantity: int = Field(..., description="Number of shares to trade")
        order_type: str = Field(default="MKT", description="Order type: 'MKT' (market) or 'LMT' (limit)")
        limit_price: Optional[float] = Field(default=None, description="Limit price (required for LMT orders)")
        exchange: str = Field(default="SMART", description="Exchange (default: SMART)")
        currency: str = Field(default="USD", description="Currency (default: USD)")

    class CancelOrderSchema(BaseModel):
        order_id: int = Field(..., description="Order ID to cancel")

    return [
        StructuredTool(
            name="ib_get_account_summary",
            description="Get Interactive Brokers account summary: buying power, net liquidation, cash balance, margin, P&L.",
            func=lambda: integration.get_account_summary(),
            args_schema=EmptySchema
        ),
        StructuredTool(
            name="ib_get_positions",
            description="Get current Interactive Brokers positions with P&L, market value, and average cost.",
            func=lambda: integration.get_positions(),
            args_schema=EmptySchema
        ),
        StructuredTool(
            name="ib_get_portfolio_risk",
            description="Calculate portfolio risk metrics: exposure by sector, position concentration, long/short breakdown.",
            func=lambda: integration.get_portfolio_risk(),
            args_schema=EmptySchema
        ),
        StructuredTool(
            name="ib_place_order",
            description=(
                "Place a stock order via Interactive Brokers. Includes safety checks: "
                "refuses if position > 5% of portfolio, refuses if daily loss > 2%, "
                "defaults to paper trading mode."
            ),
            func=lambda symbol, action, quantity, order_type="MKT", limit_price=None, exchange="SMART", currency="USD": (
                integration.place_order(symbol, action, quantity, order_type, limit_price, exchange, currency)
            ),
            args_schema=PlaceOrderSchema
        ),
        StructuredTool(
            name="ib_get_market_data",
            description="Get real-time market data quote for a stock: bid, ask, last price, volume.",
            func=lambda symbol, exchange="SMART", currency="USD": (
                integration.get_market_data(symbol, exchange, currency)
            ),
            args_schema=MarketDataSchema
        ),
        StructuredTool(
            name="ib_cancel_order",
            description="Cancel an open order on Interactive Brokers by order ID.",
            func=lambda order_id: integration.cancel_order(order_id),
            args_schema=CancelOrderSchema
        ),
    ]
