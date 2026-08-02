# THE TITANIUM AI ENGINE (OFFICIAL ULTRALYTICS HUB)
FROM ultralytics/ultralytics:latest-cpu

WORKDIR /app

# Step 1: Copy only the lightweight web + geospatial requirements
COPY requirements.txt .

# Step 2: Install web server + geospatial stack.
# rasterio / geopandas manylinux wheels bundle GDAL, so this normally
# does not need system GDAL. If a wheel build fails on this base image's
# architecture, uncomment the apt-get line below before pip install.
# RUN apt-get update && apt-get install -y --no-install-recommends \
#     gdal-bin libgdal-dev && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir -r requirements.txt

# Step 3: Copy the entire engine and UI
COPY . .

# Create necessary directories for large scans
RUN mkdir -p uploads outputs

# PORT ALIGNMENT: Hugging Face Spaces MUST use port 7860
EXPOSE 7860

CMD ["python", "main.py"]
