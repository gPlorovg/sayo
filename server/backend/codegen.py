import os
import sys
from grpc_tools import protoc

def generate_protos():
    project_root = os.path.abspath(os.path.dirname(__file__))
    proto_path = os.path.join(project_root, 'proto')
    out_path = os.path.join(project_root, 'src', 'generated')
    
    if not os.path.exists(out_path):
        os.makedirs(out_path)
        
    proto_file = os.path.join(proto_path, 'sayo.proto')
    
    print(f"Generating protos from {proto_file} to {out_path}...")
    
    command = [
        'grpc_tools.protoc',
        f'-I{proto_path}',
        f'--python_out={out_path}',
        f'--grpc_python_out={out_path}',
        proto_file
    ]
    
    if protoc.main(command) != 0:
        print("Error: protoc failed.")
        sys.exit(1)
    
    # Python protobuf imports are messy. We need to fix the import in the generated grpc file.
    # sayo_pb2_grpc.py will define `import sayo_pb2`.
    # But since it's in `src/generated`, and we import it from there, it usually works if we treat `generated` as a package.
    # Let's add __init__.py to generated
    if not os.path.exists(os.path.join(out_path, '__init__.py')):
        with open(os.path.join(out_path, '__init__.py'), 'w') as f:
            f.write('')
        
    print("Done.")

if __name__ == "__main__":
    generate_protos()
