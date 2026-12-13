"""S01 환경 확인 스크립트 (뼈대). TODO 부분을 직접 채우세요.

실행: Anaconda Prompt에서
    conda activate n6tab
    cd %USERPROFILE%\\Desktop\\tab_inspector
    python env_check.py
"""
import torch
import onnx
import onnxruntime as ort

print("torch", torch.__version__, "CUDA build", torch.version.cuda)
print("GPU", torch.cuda.is_available(), torch.cuda.get_device_name(0))
print("onnx", onnx.__version__, "onnxruntime", ort.__version__)

# TODO: 같은 입력으로 3x3 Conv2d(입력 3채널 -> 출력 8채널)를 CPU와 GPU에서 각각 실행하고
#       두 결과의 최대 절대 차이를 출력해 보세요. (완료 기준: 1e-4 이하)

dummy_data = torch.randn(1, 3, 256, 256)
gpu = torch.nn.Conv2d(3, 8, 3, 1).to("cuda")
state = gpu.state_dict()
cpu = torch.nn.Conv2d(3, 8, 3, 1).to("cpu")
cpu.load_state_dict(state)
delta = (gpu(dummy_data.to("cuda")).cpu() - cpu(dummy_data.to("cpu"))).abs().max()
print(delta)
#
# 도전(선택): 채널을 64 -> 64로 늘리면 차이가 어떻게 바뀌나요? 이유를 찾아보세요.
