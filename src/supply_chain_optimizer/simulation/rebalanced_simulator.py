
from .simulator import SupplyChainSimulator


class RebalancedSupplyChainSimulator(SupplyChainSimulator):

    def __init__(self, project_root, coverage_days=3):
        super().__init__(project_root, coverage_days)

        self.transfer_cost = self.config["transportation"][
            "warehouse_transfer_cost_per_unit"
        ]

        self.transfer_logs = []
        self.total_transfer_cost = 0.0
        self.daily_transfer_cost = 0.0

    def _rebalance_inventory(self, day):

        day_cost = 0.0

        for product in self.products:

            surplus = {}
            deficit = {}

            # Calculate each warehouse's target stock.
            for warehouse in self.warehouses:

                demand_total = self.allocated_demand[
                    (warehouse, product)
                ]

                average_daily_demand = (
                    demand_total / max(len(self.dates), 1)
                )

                target_stock = (
                    average_daily_demand * self.coverage_days
                )

                current_stock = self.inventory[
                    (warehouse, product)
                ]

                difference = current_stock - target_stock

                if difference > 1e-9:
                    surplus[warehouse] = difference

                elif difference < -1e-9:
                    deficit[warehouse] = -difference

            # Prioritize warehouses with the largest stock deficits.
            receivers = sorted(
                deficit,
                key=lambda w: deficit[w],
                reverse=True
            )

            for receiver in receivers:

                if deficit[receiver] <= 1e-9:
                    continue

                # Consider only warehouses with available surplus.
                donors = sorted(
                    [
                        donor for donor in surplus
                        if donor != receiver
                        and donor in self.transfer_cost
                        and receiver in self.transfer_cost[donor]
                    ],
                    key=lambda donor: float(
                        self.transfer_cost[donor][receiver]
                    )
                )

                for donor in donors:

                    quantity = min(
                        surplus[donor],
                        deficit[receiver]
                    )

                    if quantity <= 1e-9:
                        continue

                    unit_cost = float(
                        self.transfer_cost[donor][receiver]
                    )

                    transfer_cost = quantity * unit_cost

                    # Execute the same-product inventory transfer.
                    self.inventory[(donor, product)] -= quantity
                    self.inventory[(receiver, product)] += quantity

                    surplus[donor] -= quantity
                    deficit[receiver] -= quantity

                    day_cost += transfer_cost

                    self.transfer_logs.append({
                        "date": day,
                        "product_id": product,
                        "from_warehouse": donor,
                        "to_warehouse": receiver,
                        "quantity": quantity,
                        "unit_transfer_cost": unit_cost,
                        "transfer_cost": transfer_cost
                    })

                    if deficit[receiver] <= 1e-9:
                        break

        self.total_transfer_cost += day_cost
        self.daily_transfer_cost = day_cost

    def _fulfil_demand(self, day, day_forecasts):

        # Rebalance before fulfilling the day's demand.
        self.daily_transfer_cost = 0.0
        self._rebalance_inventory(day)

        return super()._fulfil_demand(day, day_forecasts)

    def get_results(self):

        results = super().get_results()

        transfers = __import__("pandas").DataFrame(
            self.transfer_logs
        )

        daily = results["daily"].copy()

        transfer_by_date = {}

        if not transfers.empty:
            transfer_by_date = (
                transfers.groupby("date")["transfer_cost"]
                .sum()
                .to_dict()
            )

        daily["transfer_cost"] = (
            daily["date"].map(transfer_by_date).fillna(0.0)
        )

        summary = results["summary"].copy()

        summary["total_transfer_cost"] = (
            self.total_transfer_cost
        )

        summary["total_cost"] = (
            summary["total_cost"] + self.total_transfer_cost
        )

        summary["warehouse_transfers"] = len(transfers)

        results["summary"] = summary
        results["daily"] = daily
        results["transfers"] = transfers

        return results
