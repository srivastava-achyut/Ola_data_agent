import os
import sys
import re
from dotenv import load_dotenv
from agents.etl_analyst import etl_analyst
from agents.sql_analyst import sql_analyst
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__),'..')))
load_dotenv(os.path.abspath(os.path.join(os.path.dirname(__file__),'..','.env')))
from utils.llm_pick import pick_llm
from utils.etl_tools import ETLTools
from Models.schema import RouterSchema,DataAgentSchema
from langchain_core.messages import AIMessage,HumanMessage,ToolMessage
from langgraph.graph import StateGraph,START,END
from langchain.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI


llm = pick_llm("gemini")
llm_router=llm.with_structured_output(RouterSchema)
# print(llm_router.invoke("I want to extract data from an API  and save it as a CSV file."))


def router_node(state:DataAgentSchema):
    message=state.messages[-1].content
    route_response_dict=llm_router.invoke(message).model_dump()
    route_response=route_response_dict['answer']
    state.route_response=route_response
    return state

def etl_node(state:DataAgentSchema):
    message=state.messages[-1].content
    response=etl_analyst.invoke({
        "messages":[HumanMessage(content=f"""
          {message}""")]
    })
    state.messages=state.messages+[response]
    return state

def sql_node(state:DataAgentSchema):
    message=state.messages[-1].content
    input_schema={
            "messages": [],
            "user_question": f"{message}",
            "curated_question": "",
            "prompt_query_context": "",
            "generated_sql_query": "",
            "is_safe": "No",
            "comments": "",
            "sql_query_result": "",
            "final_answer": ""
        }
    response=sql_analyst.invoke(input_schema)
    state.messages=state.messages+[response]
    return state

data_agent_graph=StateGraph(DataAgentSchema)
data_agent_graph.add_node("router_node",router_node)
data_agent_graph.add_node("etl_node",etl_node)
data_agent_graph.add_node("sql_node",sql_node)
data_agent_graph.add_edge(START,"router_node")

def route_edge(state:DataAgentSchema)->str:
    if state.route_response=="sql":
        return "sql_node"
    elif state.route_response=="etl":
        return "etl_node"
    else:
        raise ValueError(f"Invalid route response: {state.route_response}")


data_agent_graph.add_conditional_edges("router_node", route_edge,
                                      {
                                          "sql_node": "sql_node",
                                          "etl_node": "etl_node"
                                      })



data_agent=data_agent_graph.compile()

from IPython.display import display,Image
img=Image(sql_analyst.get_graph().draw_mermaid_png())
with open("sql_analyst_graph.png","wb") as f:
    f.write(img.data)



if __name__=="__main__":
    response=data_agent.invoke(
        {"messages":[HumanMessage(content=f"""What are the different types of payment Methods we have in 
        in our database"""
        )],
        "route_response":""}


    )
    print(response)
    
    




