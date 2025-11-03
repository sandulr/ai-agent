from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langgraph.prebuilt import create_react_agent
from dotenv import load_dotenv

load_dotenv()

@tool
def calculator(a: float,b: float) -> str:
    """Useful to perform basic Arithmetic calculations with numbers"""
    #print("Tool has been called.")
    return f"The sum of {a} and {b} is {a+b}" #Only does the addition


@tool
def say_hi(name: str) -> str:
    """Useful for greeting a user"""
    return f"Hello {name}!, I hope you are doing great today."


# Just like above, you can create any tool just to pretty much do anything with the AI model

def main():
    model = ChatOpenAI(temperature=0)

    tools = [calculator, say_hi]

    agent_executor = create_react_agent(model, tools)

    print("Welcome! I'm your AI assistant. Type 'quit' to exit.")
    print("You can ask me to perform calculations or chat with me.")

    while True:
        user_input = input("\nYou: ").strip() # .strip() removes the whitespaces in the beginning and from the end

        if user_input == "quit":
            break
        
        print("\nAssistant: ", end="") #end="" makes the python default \n in the end override to ""

        for chunk in agent_executor.stream(
            {"messages": [HumanMessage(content=user_input)]}
        ):
            if "agent" in chunk and "messages" in chunk["agent"]:
                for message in chunk["agent"]["messages"]:
                    print(message.content, end="")
        print()

if __name__ == "__main__":
    main()
