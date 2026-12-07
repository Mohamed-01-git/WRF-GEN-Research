# Define the base image as wrf
FROM openeuler/wrf:latest

ENV DEBIAN_FRONTEND=noninteractive

ENV LD_LIBRARY_PATH=/usr/local/lib64:${LD_LIBRARY_PATH}

# Install wget , miniconda and yq

RUN dnf install -y wget && dnf clean all

RUN wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh && \
	bash /tmp/miniconda.sh -b -p /opt/conda && \
	rm /tmp/miniconda.sh


RUN wget https://github.com/mikefarah/yq/releases/latest/download/yq_linux_amd64 -O /usr/local/bin/yq &&\
    chmod +x /usr/local/bin/yq


ENV PATH=/opt/conda/bin:$PATH

WORKDIR /app

COPY . /app

RUN conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main && \
    conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r && \
    conda env create -f /app/wrf_gen.yml && \
    conda clean -a -y

ENV PATH=/opt/conda/envs/wrf_gen/bin:$PATH

RUN chmod +x /app/bash_scripts/*.sh

ENTRYPOINT ["/app/bash_scripts/wrfgen.sh"]
