FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=5000

WORKDIR /srv

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Only what the API needs at run time
COPY src/ src/
COPY app/ app/
COPY models/ models/

EXPOSE 5000

# gunicorn = production WSGI server; access log to stdout so it shows in `docker logs`
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", "--access-logfile", "-", "--chdir", "app", "app:app"]
