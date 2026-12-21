FROM python:3.14-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py rag.py analysis_tools.py indexer.py universe.py language.py ./
ENV HOME=/tmp
USER 10001
EXPOSE 8501
CMD ["streamlit","run","app.py","--server.address=0.0.0.0","--server.headless=true"]
