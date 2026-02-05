import asyncio
import logging
import sys
import os

# Add the parent directory to sys.path to allow importing 'generated'
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import grpc
from generated import sayo_pb2
from generated import sayo_pb2_grpc

# Configure Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("Gateway")

class SayoService(sayo_pb2_grpc.SayoServiceServicer):
    async def Ping(self, request, context):
        return sayo_pb2.PingResponse(message="pong")

    async def StreamingRecognize(self, request_iterator, context):
        config = None
        logger.info("New StreamingRecognize connection established.")

        try:
            async for request in request_iterator:
                if request.HasField("config"):
                    config = request.config
                    logger.info(f"Received Config: Model={config.model_id}, Lang={config.language_code}, "
                                f"Rate={config.sample_rate_hertz}, "
                                f"VAD_Thresh={config.vad_threshold}, DryRun={config.dry_run}")
                    
                    # Validation (Mock)
                    if config.sample_rate_hertz != 48000 and config.sample_rate_hertz != 0:
                        logger.warning(f"Client sent {config.sample_rate_hertz}Hz. We recommend 48000Hz.")
                        
                elif request.HasField("audio_content"):
                    if not config:
                        await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "First message must be config.")
                        return

                    # Audio Processing Logic
                    if config.dry_run:
                        # MOCK LOGIC for Testing (No Model)
                        import random
                        # Emulate processing latency randomly
                        # await asyncio.sleep(0.01) 
                        
                        if random.random() < 0.01: # Rare Ack for throughput test
                            yield sayo_pb2.StreamingRecognizeResponse(
                                transcript="[Dry Run] Ack",
                                is_final=False,
                                confidence=1.0,
                                metadata={"mode": "dry_run"}
                            )
                    else:
                        # MAIN LOGIC (Placeholder for Ray Actor connection)
                        pass 
                        # In the future:
                        # await self.ray_handler.push_audio(request.audio_content)
                        
        except Exception as e:
            logger.error(f"Stream error: {e}")
            raise

async def serve():
    server = grpc.aio.server()
    sayo_pb2_grpc.add_SayoServiceServicer_to_server(SayoService(), server)
    listen_addr = '[::]:50051'
    server.add_insecure_port(listen_addr)
    logger.info(f"Gateway listening on {listen_addr}")
    await server.start()
    await server.wait_for_termination()

if __name__ == '__main__':
    try:
        asyncio.run(serve())
    except KeyboardInterrupt:
        logger.info("Stopping Gateway...")
