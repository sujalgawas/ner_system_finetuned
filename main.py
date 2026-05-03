from  fastapi import FastAPI 

app = FastAPI()

@app.get('/')
async def test():
    return {"message":"backend for ner system for job description is working"}, 200