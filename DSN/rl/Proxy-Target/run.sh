export http_proxy=http://hk-mmhttpproxy.woa.com:11113
export https_proxy=http://hk-mmhttpproxy.woa.com:11113

pip install -r requirements.txt
pip install /mnt/cephfs/changzelv/Proxy-Target/causal_conv1d-1.5.3.post1+cu11torch2.4cxx11abiTRUE-cp312-cp312-linux_x86_64.whl

python main.py --env Ant-v4  --proxy Yes --spiking_neurons LIF 

sleep 999999999999
