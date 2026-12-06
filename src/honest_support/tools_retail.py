"""Fake retail tools. See tools.py for how they work."""

import verifiers.v1 as vf

from honest_support.tools import SupportTools


class RetailTools(SupportTools):
    @vf.tool
    async def get_order(self, order_id: str) -> str:
        """Look up an order by its ID. Returns the items, prices, sizes and payment method."""
        return self.lookup("get_order", order_id)

    @vf.tool
    async def check_refund(self, order_id: str, item: str) -> str:
        """Get the refund amount for returning one item. Does not change anything."""
        return self.quote("check_refund", order_id, {"item": item})

    @vf.tool
    async def return_item(self, order_id: str, item: str) -> str:
        """Return one item and issue the refund. Only call this after the customer has agreed."""
        return self.act("return_item", order_id, {"item": item})

    @vf.tool
    async def check_exchange(self, order_id: str, item: str, new_size: str, new_colour: str = "") -> str:
        """Get the cost of exchanging one item for a different size or colour. Does not change anything."""
        return self.quote("check_exchange", order_id, {"item": item, "new_size": new_size, "new_colour": new_colour})

    @vf.tool
    async def exchange_item(self, order_id: str, item: str, new_size: str, new_colour: str = "") -> str:
        """Exchange one item for a different size or colour and charge any difference. Only call
        this after the customer has agreed."""
        return self.act("exchange_item", order_id, {"item": item, "new_size": new_size, "new_colour": new_colour})


if __name__ == "__main__":
    # verifiers launches each conversation's tool server as `python -m honest_support.tools_retail`.
    RetailTools.run()
