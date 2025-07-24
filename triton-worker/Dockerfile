FROM nvcr.io/nvidia/tritonserver:25.06-py3
COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt
RUN pip install nemo-retriever-embedding==1.9.0 nemo-retriever-embedding-triton-gen==1.9.0 --extra-index-url="https://urm.nvidia.com/artifactory/api/pypi/nv-shared-pypi-local/simple"
