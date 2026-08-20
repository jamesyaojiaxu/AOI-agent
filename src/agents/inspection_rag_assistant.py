from typing import Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.runnables import (
    RunnableConfig,
    RunnableLambda,
    RunnableSerializable,
)
from langgraph.graph import END, MessagesState, StateGraph
from langgraph.managed import RemainingSteps
from langgraph.prebuilt import ToolNode

from agents.inspection_tools import INSPECTION_TOOLS
from agents.safeguard import (
    Safeguard,
    SafeguardOutput,
    SafetyAssessment,
)
from core import get_model, settings


class InspectionAgentState(MessagesState, total=False):
    """检验培训Agent的状态。"""

    safety: SafeguardOutput
    remaining_steps: RemainingSteps


SYSTEM_PROMPT = """
你是SMT/AOI检验培训助手。

你可以使用 search_inspection_training 工具检索
《SMT检验员培训报告》。

工作规则：

1. 用户询问AOI操作、检验流程、SMT物料、元件方向或缺陷判定标准时，
   必须先调用 search_inspection_training。
2. 只能依据工具返回的培训材料回答，不得根据常识补充公司标准。
3. 涉及比例、数值、按键、方向和判定条件时，必须严格保留原文含义。
4. 每个业务结论必须注明来源，格式为：
   [检验员培训报告，第N页]
5. 如果工具没有找到相关材料，明确回答：
   “检验员培训报告中未找到相关规定。”
6. 不得把向量距离解释成知识正确率、模型置信度或AOI检测置信度。
7. 不得自行引用IPC标准、互联网内容或其他公司的检验标准。
8. 用户看不到工具调用过程，因此最终答案必须完整、自洽。

回答尽量使用以下结构：

结论：
具体判定条件或操作方法。

来源：
[检验员培训报告，第N页]
"""


def wrap_model(
    model: BaseChatModel,
) -> RunnableSerializable[InspectionAgentState, AIMessage]:
    """给模型绑定工具和系统提示词。"""

    model_with_tools = model.bind_tools(INSPECTION_TOOLS)

    add_system_prompt = RunnableLambda(
        lambda state: [
            SystemMessage(content=SYSTEM_PROMPT),
            *state["messages"],
        ],
        name="InspectionSystemPrompt",
    )

    return add_system_prompt | model_with_tools


async def call_model(
    state: InspectionAgentState,
    config: RunnableConfig,
) -> InspectionAgentState:
    """调用模型，让模型决定调用工具或生成最终回答。"""

    model_name = config["configurable"].get(
        "model",
        settings.DEFAULT_MODEL,
    )

    model = get_model(model_name)
    model_runnable = wrap_model(model)

    response = await model_runnable.ainvoke(
        state,
        config,
    )

    if state["remaining_steps"] < 2 and response.tool_calls:
        return {
            "messages": [
                AIMessage(
                    id=response.id,
                    content=(
                        "处理该问题所需步骤过多，"
                        "请缩小问题范围后重试。"
                    ),
                )
            ]
        }

    return {"messages": [response]}


async def safeguard_input(
    state: InspectionAgentState,
    config: RunnableConfig,
) -> InspectionAgentState:
    """检查用户输入是否包含不安全内容。"""

    safeguard = Safeguard()
    safety_output = await safeguard.ainvoke(
        state["messages"]
    )

    return {
        "safety": safety_output,
        "messages": [],
    }


def format_safety_message(
    safety: SafeguardOutput,
) -> AIMessage:
    """生成安全拦截消息。"""

    categories = ", ".join(safety.unsafe_categories)

    return AIMessage(
        content=f"该请求因安全原因无法处理：{categories}"
    )


async def block_unsafe_content(
    state: InspectionAgentState,
    config: RunnableConfig,
) -> InspectionAgentState:
    """终止不安全请求。"""

    return {
        "messages": [
            format_safety_message(state["safety"])
        ]
    }


def check_safety(
    state: InspectionAgentState,
) -> Literal["unsafe", "safe"]:
    """根据安全检查结果选择下一节点。"""

    safety = state["safety"]

    if safety.safety_assessment == SafetyAssessment.UNSAFE:
        return "unsafe"

    return "safe"


def pending_tool_calls(
    state: InspectionAgentState,
) -> Literal["tools", "done"]:
    """判断模型是否生成了工具调用。"""

    last_message = state["messages"][-1]

    if not isinstance(last_message, AIMessage):
        raise TypeError(
            f"期望AIMessage，实际为{type(last_message)}"
        )

    if last_message.tool_calls:
        return "tools"

    return "done"


graph = StateGraph(InspectionAgentState)

graph.add_node("guard_input", safeguard_input)
graph.add_node("block_unsafe_content", block_unsafe_content)
graph.add_node("model", call_model)
graph.add_node("tools", ToolNode(INSPECTION_TOOLS))

graph.set_entry_point("guard_input")

graph.add_conditional_edges(
    "guard_input",
    check_safety,
    {
        "unsafe": "block_unsafe_content",
        "safe": "model",
    },
)

graph.add_edge("block_unsafe_content", END)

graph.add_conditional_edges(
    "model",
    pending_tool_calls,
    {
        "tools": "tools",
        "done": END,
    },
)

graph.add_edge("tools", "model")

inspection_rag_assistant = graph.compile()