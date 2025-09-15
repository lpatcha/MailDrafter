from multiprocessing import context
import os
from sre_parse import State
from tkinter import S
from dotenv import load_dotenv
import json
from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langgraph.graph import StateGraph
import data
from schemas.StateSchema import StateSchema
from prompts.profileInfo import profileInfo, example_emails

class EmailGenerator:
    def extract_text(self, fileType = "LINKEDIN"):
        
        if fileType == 'LINKEDIN':
            file_path = './resources/Profile.pdf'
        elif fileType == 'RESUME':
            file_path = './resources/Lokesh_patchala.pdf'
        else:
            raise ValueError("Invalid type")
        reader = PdfReader(file_path)
        return " ".join([page.extract_text() for page in reader.pages])

    def getRetriverNode(self, state):
        
        docs = self.retriever.get_relevant_documents(state.description)
        documents_as_dicts = []
        for doc in docs:
            documents_as_dicts.append({
                "page_content": doc.page_content,
                "metadata": doc.metadata
            })
        return {"context": documents_as_dicts}
    
    # this node adds more context to to the agent
    def trainNode(self, state):
        formatted_context = "\n".join([
            f"Content: {item.get('page_content', '')}\nMetadata: {item.get('metadata', {})}" 
            for item in state.context
        ])

        prompt = f"""
                You are an assistant specialized in extracting key information and drafting professional emails.  
                Your tasks are:  
                1. Extract all relevant email addresses and contact numbers.  
                2. Draft a concise, professional mail tailored to the job description (JD).  
                3. Only consider contract positions (C2C).
                4. Strictly no to full time roles.

                Guidelines for drafting mails:  
                - Keep the email clear, professional, and not overly long.  
                - Match only the skills that appear in the candidate's resume or LinkedIn PDF with those mentioned in the JD.  
                - Do not blindly copy everything from the JD.  
                - If an essential skill is missing from the resume but is critical for the role, you may add it — but only in exceptional cases.  
                - Candidate profile info {profileInfo}. in the signature section and and the places where the candidate info is required replace it with the provided info.
                - {example_emails} these are some of the emails that where done and approved by the recipient. try to mimic his style while drafting the emails.

                Input Context: {formatted_context} 
                Job Description: {state.description}
                Return output strictly in JSON format with the following structure dont and any markup or things like json before starting the string:
                {{
                "mails": [list of extracted email addresses as strings],
                "contact_numbers": [list of extracted phone numbers as strings],
                "mail_draft": "the drafted mail text"
                "job_id": {state.job_id}
                }}
                """
        model = ChatOpenAI(api_key=self.api_key, model="gpt-4o-mini")
        response = model.invoke(prompt)
        response = json.loads(response.content)
        return {"output": response}

    def __init__(self):
        #load envs
        load_dotenv()
        self.api_key = os.getenv("API_KEY1")
        linkedin_text = self.extract_text()
        resume_text = self.extract_text('RESUME')
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = text_splitter.split_text(linkedin_text + resume_text)
        embeddings = OpenAIEmbeddings(api_key=self.api_key)
        vectorstore = FAISS.from_texts(chunks, embeddings)
        self.retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
        self.graph = StateGraph(state_schema=StateSchema)
        self.graph.add_node("START", lambda state: state.model_dump() if isinstance(state, StateSchema) else state)       # dummy entrypoint
        self.graph.add_node("retriever", self.getRetriverNode)  # your first processing node
        self.graph.add_node("llm", self.trainNode)             # second node
        self.graph.add_edge("START", "retriever")
        self.graph.add_edge("retriever", "llm")
        self.graph.set_entry_point("START")
        self.app = self.graph.compile()



if __name__ == "__main__":
    mailGenerator = EmailGenerator()
    results = []
    for job in data.jobs:
        state_instance = StateSchema(
            description=job.get("description", "This is a job description."),
            context=[],
            output=None,
            job_id=job.get("job_id", None)
        )
        state_dict = state_instance.model_dump()
        output = mailGenerator.app.invoke(state_dict)  # Pass job dict as state
        results.append(output["output"])       # Extract JSON mail result
    
    print(results)


