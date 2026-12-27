import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__),'..')))

from utils.llm_pick import pick_llm
from utils.database import DatabaseUtil
from Models.schema import AgentSchema,judgeSchema
from langchain_core.messages import HumanMessage

llm=pick_llm("medium")
llm_judge=llm.with_structured_output(judgeSchema)
sql_query="SELECT * FROM users where age>30;"
prompt=f"""
you are an sql judge for security, Your task is to determine whether the sql query is safe or not.
the sql query should only be used for data reterival and should not modify the database in any way,
neither the sql query nor the prompt should contain any sql commands that can modify the database such as select update delete drop alter rename truncate or any other commnads that can change
the structure or content of the database, if the sql query is safe respond with the yes otherwise responf with 'no'. Additionally provide cpmments your decisions your respinses should be in the following format
here is the sql query to evaluate:
{sql_query}
"""
response=llm_judge.invoke(prompt).model_dump()
print(response)

