
from collections import defaultdict
from pathlib import Path

import pandas as pd

from .data import load_simulation_inputs, validate_simulation_inputs


class SupplyChainSimulator:

    def __init__(self, project_root, coverage_days=3):
        self.root = Path(project_root)
        self.data = load_simulation_inputs(self.root)
        validate_simulation_inputs(self.data)

        self.config = self.data["config"]
        self.forecasts = self.data["forecasts"].copy()
        self.initial_inventory = self.data["initial_inventory"].copy()
        self.supplier_costs = self.data["supplier_costs"].copy()
        self.supplier_capacity = self.data["supplier_capacity"].copy()

        self.coverage_days = int(coverage_days)
        if self.coverage_days < 1:
            raise ValueError("coverage_days must be at least 1")

        self.suppliers = self.config["network"]["suppliers"]
        self.warehouses = list(self.config["warehouses"].keys())
        self.stores = self.config["network"]["stores"]
        self.products = self.config["network"]["products"]

        self.warehouse_capacity = {
            w: float(self.config["warehouses"][w]["capacity_units"])
            for w in self.warehouses
        }

        self.supplier_daily_capacity = (
            self.supplier_capacity.set_index("supplier_id")
            ["daily_capacity_units"].to_dict()
        )

        self.supplier_lead_time = (
            self.supplier_capacity.set_index("supplier_id")
            ["lead_time_days"].to_dict()
        )

        self.procurement_cost = (
            self.supplier_costs
            .set_index(["supplier_id", "product_id"])
            ["unit_procurement_cost"].to_dict()
        )

        self.inbound_cost = self.config["transportation"][
            "supplier_to_warehouse_cost_per_unit"
        ]

        self.outbound_cost = self.config["transportation"][
            "warehouse_to_store_cost_per_unit"
        ]

        self.holding_cost_rate = float(
            self.config["costs"]["daily_storage_cost_per_unit"]
        )
        self.shortage_penalty = float(
            self.config["costs"]["shortage_penalty_per_unit"]
        )

        self.forecasts["date"] = self.forecasts["date"].astype(str)
        self.dates = sorted(self.forecasts["date"].unique())

        self.inventory = {
            (row.warehouse_id, row.product_id): float(row.initial_inventory)
            for row in self.initial_inventory.itertuples()
        }

        self.initial_inventory_total = sum(self.inventory.values())

        self.route_order = {
            store: sorted(
                self.warehouses,
                key=lambda w: float(self.outbound_cost[w][store])
            )
            for store in self.stores
        }

        self.allocated_demand = defaultdict(float)

        for row in self.forecasts.itertuples():
            preferred = self.route_order[row.store_id][0]
            self.allocated_demand[(preferred, row.item_id)] += float(
                row.demand_expected
            )

        self.daily_logs = []
        self.procurement_logs = []
        self.shipment_logs = []
        self.shortage_logs = []
        self.pipeline = defaultdict(list)

        self.total_procurement_cost = 0.0
        self.total_inbound_transport_cost = 0.0
        self.total_outbound_transport_cost = 0.0
        self.total_holding_cost = 0.0
        self.total_shortage_cost = 0.0

    def _warehouse_total_inventory(self, warehouse):
        return sum(
            self.inventory[(warehouse, product)]
            for product in self.products
        )

    def _pipeline_quantity(self, warehouse):
        return sum(
            order["quantity"]
            for orders in self.pipeline.values()
            for order in orders
            if order["warehouse_id"] == warehouse
        )

    def _receive_arrivals(self, day_index):
        arrivals = self.pipeline.pop(day_index, [])

        for order in arrivals:
            key = (order["warehouse_id"], order["product_id"])
            self.inventory[key] += order["quantity"]
            order["status"] = "received"

    def _fulfil_demand(self, day, day_forecasts):
        day_demand = 0.0
        fulfilled = 0.0
        outbound_cost = 0.0
        shortage = 0.0

        for row in day_forecasts.itertuples():
            store = row.store_id
            product = row.item_id
            demand = float(row.demand_expected)

            day_demand += demand
            remaining = demand

            for warehouse in self.route_order[store]:
                key = (warehouse, product)
                available = self.inventory[key]
                shipped = min(available, remaining)

                if shipped > 0:
                    self.inventory[key] -= shipped
                    remaining -= shipped

                    unit_cost = float(self.outbound_cost[warehouse][store])
                    shipment_cost = shipped * unit_cost
                    outbound_cost += shipment_cost

                    self.shipment_logs.append({
                        "date": day,
                        "warehouse_id": warehouse,
                        "store_id": store,
                        "product_id": product,
                        "quantity": shipped,
                        "unit_transport_cost": unit_cost,
                        "transport_cost": shipment_cost
                    })

                if remaining <= 1e-9:
                    remaining = 0.0
                    break

            fulfilled += demand - remaining
            shortage += remaining

            if remaining > 1e-9:
                self.shortage_logs.append({
                    "date": day,
                    "store_id": store,
                    "product_id": product,
                    "unmet_demand": remaining
                })

        return day_demand, fulfilled, shortage, outbound_cost

    def _procure(self, day, day_index):
        supplier_remaining = {
            supplier: float(self.supplier_daily_capacity[supplier])
            for supplier in self.suppliers
        }

        orders_today = 0.0
        procurement_cost_today = 0.0
        inbound_cost_today = 0.0

        candidates = []

        for warehouse in self.warehouses:
            for product in self.products:
                key = (warehouse, product)

                demand_total = self.allocated_demand[key]
                average_daily_demand = demand_total / max(len(self.dates), 1)
                target_stock = average_daily_demand * self.coverage_days

                on_hand = self.inventory[key]

                pipeline_stock = sum(
                    order["quantity"]
                    for orders in self.pipeline.values()
                    for order in orders
                    if (
                        order["warehouse_id"] == warehouse
                        and order["product_id"] == product
                    )
                )

                gap = max(0.0, target_stock - on_hand - pipeline_stock)

                if gap > 1e-9:
                    candidates.append((gap, warehouse, product))

        candidates.sort(reverse=True, key=lambda x: x[0])

        for gap, warehouse, product in candidates:
            warehouse_space = (
                self.warehouse_capacity[warehouse]
                - self._warehouse_total_inventory(warehouse)
                - self._pipeline_quantity(warehouse)
            )

            quantity_to_order = min(gap, max(0.0, warehouse_space))

            if quantity_to_order <= 1e-9:
                continue

            supplier_options = []

            for supplier in self.suppliers:
                landed_cost = (
                    float(self.procurement_cost[(supplier, product)])
                    + float(self.inbound_cost[supplier][warehouse])
                )
                supplier_options.append((landed_cost, supplier))

            supplier_options.sort()

            for _, supplier in supplier_options:
                available_capacity = supplier_remaining[supplier]

                if available_capacity <= 1e-9:
                    continue

                order_quantity = min(
                    quantity_to_order, available_capacity
                )

                lead_time = int(self.supplier_lead_time[supplier])
                arrival_index = day_index + lead_time

                if arrival_index >= len(self.dates):
                    continue

                unit_procurement = float(
                    self.procurement_cost[(supplier, product)]
                )
                unit_inbound = float(self.inbound_cost[supplier][warehouse])

                order_procurement_cost = order_quantity * unit_procurement
                order_inbound_cost = order_quantity * unit_inbound

                order = {
                    "order_date": day,
                    "arrival_date": str(self.dates[arrival_index]),
                    "supplier_id": supplier,
                    "warehouse_id": warehouse,
                    "product_id": product,
                    "quantity": order_quantity,
                    "unit_procurement_cost": unit_procurement,
                    "unit_inbound_cost": unit_inbound,
                    "procurement_cost": order_procurement_cost,
                    "inbound_transport_cost": order_inbound_cost,
                    "status": "scheduled"
                }

                self.pipeline[arrival_index].append(order)
                self.procurement_logs.append(order)

                supplier_remaining[supplier] -= order_quantity
                quantity_to_order -= order_quantity

                orders_today += order_quantity
                procurement_cost_today += order_procurement_cost
                inbound_cost_today += order_inbound_cost

                if quantity_to_order <= 1e-9:
                    break

        return orders_today, procurement_cost_today, inbound_cost_today

    def run(self):
        for day_index, day in enumerate(self.dates):
            day = str(day)

            self._receive_arrivals(day_index)

            day_forecasts = self.forecasts[
                self.forecasts["date"] == day
            ]

            demand, fulfilled, shortage, outbound_cost = (
                self._fulfil_demand(day, day_forecasts)
            )

            end_inventory = sum(self.inventory.values())
            holding_cost = end_inventory * self.holding_cost_rate

            orders, procurement_cost, inbound_cost = self._procure(
                day, day_index
            )

            shortage_cost = shortage * self.shortage_penalty

            self.total_outbound_transport_cost += outbound_cost
            self.total_holding_cost += holding_cost
            self.total_shortage_cost += shortage_cost
            self.total_procurement_cost += procurement_cost
            self.total_inbound_transport_cost += inbound_cost

            self.daily_logs.append({
                "date": day,
                "demand": demand,
                "fulfilled_demand": fulfilled,
                "shortage": shortage,
                "fulfilment_rate": fulfilled / demand if demand > 0 else 1.0,
                "ending_inventory": end_inventory,
                "orders_placed": orders,
                "procurement_cost": procurement_cost,
                "inbound_transport_cost": inbound_cost,
                "outbound_transport_cost": outbound_cost,
                "holding_cost": holding_cost,
                "shortage_cost": shortage_cost
            })

        return self.get_results()

    def get_results(self):
        daily = pd.DataFrame(self.daily_logs)
        procurement = pd.DataFrame(self.procurement_logs)
        shipments = pd.DataFrame(self.shipment_logs)
        shortages = pd.DataFrame(self.shortage_logs)

        total_demand = daily["demand"].sum()
        total_fulfilled = daily["fulfilled_demand"].sum()
        total_shortage = daily["shortage"].sum()

        total_cost = (
            self.total_procurement_cost
            + self.total_inbound_transport_cost
            + self.total_outbound_transport_cost
            + self.total_holding_cost
            + self.total_shortage_cost
        )

        summary = {
            "total_demand": float(total_demand),
            "fulfilled_demand": float(total_fulfilled),
            "unmet_demand": float(total_shortage),
            "fulfilment_rate": (
                float(total_fulfilled / total_demand)
                if total_demand > 0 else 1.0
            ),
            "total_procurement_cost": self.total_procurement_cost,
            "total_inbound_transport_cost": self.total_inbound_transport_cost,
            "total_outbound_transport_cost": self.total_outbound_transport_cost,
            "total_holding_cost": self.total_holding_cost,
            "total_shortage_cost": self.total_shortage_cost,
            "total_cost": total_cost,
            "initial_inventory": self.initial_inventory_total,
            "ending_inventory": float(sum(self.inventory.values())),
            "orders_placed": len(procurement),
            "shipments": len(shipments)
        }

        return {
            "summary": summary,
            "daily": daily,
            "procurement": procurement,
            "shipments": shipments,
            "shortages": shortages,
            "ending_inventory": self.inventory.copy()
        }
