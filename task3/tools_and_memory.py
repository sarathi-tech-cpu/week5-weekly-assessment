import asyncio
import json

ORDERS = {
    "1001": {"status": "Shipped", "total": 1200},
    "1002": {"status": "Processing", "total": 850},
}

CUSTOMERS = {
    "C1": {"name": "Arun", "tier": "Gold"},
    "C2": {"name": "Priya", "tier": "Silver"},
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_order_status",
            "description": "Look up an order status and total by order_id.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_customer",
            "description": "Fetch customer profile details by customer_id.",
            "parameters": {
                "type": "object",
                "properties": {"customer_id": {"type": "string"}},
                "required": ["customer_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_discount",
            "description": "Calculate final price after applying a percentage discount.",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "number"},
                    "percent": {"type": "number"},
                },
                "required": ["amount", "percent"],
            },
        },
    },
]


def execute_tool(name, args):
    try:
        if name == "get_order_status":
            order_id = args.get("order_id")
            if not order_id:
                return {"error": "Invalid argument: order_id is required"}
            order = ORDERS.get(str(order_id))
            if not order:
                return {"error": f"Order {order_id} not found"}
            return order

        if name == "get_customer":
            customer_id = args.get("customer_id")
            if not customer_id:
                return {"error": "Invalid argument: customer_id is required"}
            customer = CUSTOMERS.get(str(customer_id))
            if not customer:
                return {"error": f"Customer {customer_id} not found"}
            return customer

        if name == "calculate_discount":
            amount = args.get("amount")
            percent = args.get("percent")
            if not isinstance(amount, (int, float)) or not isinstance(percent, (int, float)):
                return {"error": "Invalid argument: amount and percent must be numbers"}
            if percent < 0 or percent > 100:
                return {"error": "Invalid argument: percent must be between 0 and 100"}
            return {"final_amount": round(amount * (1 - percent / 100), 2)}

        return {"error": f"Unknown tool: {name}"}
    except Exception as e:
        return {"error": str(e)}


async def run_tool_loop(tool_calls, max_rounds=5):
    results = []
    for _ in range(max_rounds):
        tasks = [
            asyncio.to_thread(execute_tool, call["name"], call["arguments"])
            for call in tool_calls
        ]
        outputs = await asyncio.gather(*tasks)
        for call, out in zip(tool_calls, outputs):
            results.append({"tool_call_id": call["id"], "result": json.dumps(out)})
        break
    return results


class Conversation:
    def __init__(self, system_budget=500, history_budget=3000, output_budget=1000):
        self.system_budget = system_budget
        self.history_budget = history_budget
        self.output_budget = output_budget
        self.messages = []
        self.summary = ""

    def estimate_tokens(self, text):
        return max(1, len(text.split()) * 4 // 3)

    def add(self, role, content):
        self.messages.append({"role": role, "content": content})
        self._trim_and_summarise()

    def total_history_tokens(self):
        return sum(self.estimate_tokens(m["content"]) for m in self.messages)

    def _trim_and_summarise(self):
        if self.total_history_tokens() <= self.history_budget:
            return
        keep = self.messages[-4:]
        older = self.messages[:-4]
        facts = [m["content"] for m in older if "name is" in m["content"].lower() or "fact:" in m["content"].lower()]
        summary_text = "Summary of earlier turns: " + (" | ".join(facts) if facts else f"{len(older)} earlier turns condensed.")
        self.summary = summary_text
        self.messages = [{"role": "system", "content": self.summary}] + keep


async def demo():
    batch = [
        {"id": "c1", "name": "get_order_status", "arguments": {"order_id": "1001"}},
        {"id": "c2", "name": "get_customer", "arguments": {"customer_id": "C1"}},
        {"id": "c3", "name": "calculate_discount", "arguments": {"amount": 1200, "percent": 10}},
    ]
    res = await run_tool_loop(batch)
    print(f"Tool calls in one round: {len(res)}")

    print("\n--- Testing 4 tool error cases ---")
    for name, args in [
        ("get_order_status", {"order_id": "9999"}),
        ("calculate_discount", {"amount": 100, "percent": 150}),
        ("get_customer", {}),
        ("unknown_tool", {}),
    ]:
        print(f"Error result returned to model: {json.dumps(execute_tool(name, args))}")

    print("\n--- 15-turn Conversation with token budget & summarisation ---")
    conv = Conversation(history_budget=180)
    conv.add("user", "Fact: My name is Sarathi and I work as an AI/ML Workflow Engineer.")
    before_tokens = 0
    for i in range(1, 16):
        conv.add("user", f"Turn {i}: Can you explain how token budgets keep LLM costs under control? " * 2)
        before_tokens += conv.estimate_tokens(conv.messages[-1]["content"])
        conv.add("assistant", f"Turn {i} reply: Track tokens per turn and summarise older context.")
    print(f"Turn 15: raw history ~{before_tokens} tokens -> {conv.total_history_tokens()} after summarising")
    print(f"Early fact preserved: {'Sarathi' in conv.summary}")


if __name__ == "__main__":
    asyncio.run(demo())