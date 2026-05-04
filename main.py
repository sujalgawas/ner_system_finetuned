from  fastapi import FastAPI 
from pydantic import BaseModel
from ner import ner_function
import subprocess

class text(BaseModel):
    txt: str

app = FastAPI()

@app.get('/')
async def test():
    return {"message":"backend for ner system for job description is working"}, 200

@app.post('/get_result')
async def get_result(txt:text):
    try:
        result = ner_function(txt)
    except Exception as e:
        return {"message":f"Error while inferencing {e}"},404
    
    return {"message":"inferencing successfully done","result":result},200

@app.get("/training")
async def traning():
    try:
        subprocess.run(["python","training.py"])
        return {"message":"training is successfull started in the terminal"},200
    except Exception as e:
        return {"message":f"Error while training {e}"},404