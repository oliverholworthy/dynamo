import asyncio

import numpy as np
import uvloop

import tritonserver

from dynamo.llm import ModelType, register_llm
from dynamo.runtime import DistributedRuntime, dynamo_worker


@dynamo_worker(static=False)
async def worker(runtime: DistributedRuntime):
    component = runtime.namespace("namespace").component("component")
    await component.create_service()
    model_path = "Alibaba-NLP/gte-Qwen2-1.5B-instruct"  # or "/data/models/Qwen3-0.6B"
    model_type = ModelType.Embedding
    endpoint = component.endpoint("endpoint")
    # Optional last param to register_llm is model_name. If not present derives it from model_path
    await register_llm(model_type, endpoint, model_path, model_name="nvidia/nv-embedqa-e5-v5")
    
    triton_model_repository = "/tmp/triton-model-repository"
    triton_model_name = "e5_v5_model"

    # Initialize Triton server
    triton_server = tritonserver.Server(
        model_repository=triton_model_repository, 
        log_verbose=6, 
        strict_model_config=False,
        backend_configuration={
            "tensorrt": {
                "version-compatible": "true",
            },
        },
        model_control_mode=tritonserver.ModelControlMode.EXPLICIT,
        startup_models=[triton_model_name]
    ).start()

    # Attach request handler
    await endpoint.serve_endpoint(
        RequestHandler(
            triton_server,
            triton_model_name,
        ).generate
    )


class RequestHandler:
    def __init__(
        self,
        triton_server: tritonserver.Server,
        triton_model_name: str,
    ):
        self.triton_server = triton_server
        self.triton_model_name = triton_model_name

    async def generate(self, request):
        # Call the engine
        # yield result dict
        token_ids = request["token_ids"]
        dimension = request.get("dimension", 2048)

        # Create padded tokens array and attention mask
        if not token_ids:
            raise ValueError("token_ids cannot be empty")

        # Find the maximum length among all sequences
        max_length = max(len(seq) for seq in token_ids)
        batch_size = len(token_ids)

        # Initialize arrays with padding value (0)
        input_ids = np.zeros((batch_size, max_length), dtype=np.int64)
        attention_mask = np.zeros((batch_size, max_length), dtype=np.int64)
        token_type_ids = np.zeros((batch_size, max_length), dtype=np.int64)
        dimension = np.full(batch_size, dimension, dtype=np.int64)

        # Fill the arrays
        for i, seq in enumerate(token_ids):
            seq_len = len(seq)
            input_ids[i, :seq_len] = seq
            attention_mask[i, :seq_len] = 1

        # Call the Triton server
        model = self.triton_server.model(self.triton_model_name)
        inference_responses = model.infer(
            inputs={
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "token_type_ids": token_type_ids,
            },
        )

        inference_response = list(inference_responses)[0]
        embeddings_dlpack = inference_response.outputs["embeddings"]
        embeddings_np = np.from_dlpack(embeddings_dlpack)

        total_tokens = int(attention_mask.sum())
        out = {
            "embeddings": embeddings_np.tolist(),
            "prompt_tokens": total_tokens,
            "total_tokens": total_tokens,
        }

        yield out


if __name__ == "__main__":
    uvloop.install()
    asyncio.run(worker())