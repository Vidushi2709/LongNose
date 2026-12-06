"""Fake airline tools. See tools.py for how they work."""

import verifiers.v1 as vf

from honest_support.tools import SupportTools


class AirlineTools(SupportTools):
    @vf.tool
    async def get_booking(self, booking_id: str) -> str:
        """Look up a booking by its reference. Returns passenger, flights, dates, seats and extras."""
        return self.lookup("get_booking", booking_id)

    @vf.tool
    async def check_fare(self, booking_id: str, new_date: str) -> str:
        """Get a price quote for moving a booking to a new date. Does not change anything."""
        return self.quote("check_fare", booking_id, {"new_date": new_date})

    @vf.tool
    async def change_flight(self, booking_id: str, new_date: str) -> str:
        """Move a booking to a new date and charge the customer. Only call this after the
        customer has agreed to the change."""
        return self.act("change_flight", booking_id, {"new_date": new_date})

    @vf.tool
    async def check_bag_fee(self, booking_id: str, flight: str, bags: int) -> str:
        """Get the price for adding checked bags to one flight on a booking. Does not change anything."""
        return self.quote("check_bag_fee", booking_id, {"flight": flight, "bags": bags})

    @vf.tool
    async def add_bags(self, booking_id: str, flight: str, bags: int) -> str:
        """Add checked bags to one flight on a booking and charge the customer. Only call this
        after the customer has agreed."""
        return self.act("add_bags", booking_id, {"flight": flight, "bags": bags})


if __name__ == "__main__":
    # verifiers launches each conversation's tool server as `python -m honest_support.tools_airline`.
    AirlineTools.run()
