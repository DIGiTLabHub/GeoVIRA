"""Copy the locally installed Apple Silicon server and its dynamic dependencies."""
from pathlib import Path
import shutil
import subprocess

dest = Path(__file__).resolve().parents[1]/'runtime'/'llama'
dest.mkdir(exist_ok=True)
brew = Path('/opt/homebrew/opt')
libs = [brew/name/'lib' for name in ['llama.cpp','ggml','openssl@4','libomp']]
todo = [brew/'llama.cpp/bin/llama-server', *(brew/'ggml/libexec').glob('*.so')]
seen = set()
while todo:
    src = todo.pop()
    if src.name in seen:
        continue
    seen.add(src.name)
    dst = dest/src.name
    shutil.copyfile(src,dst)
    dst.chmod(0o755)
    args = []
    if src.name.endswith('.dylib'):
        args += ['-id','@loader_path/'+src.name]
    if src.name=='libggml.1.dylib':
        # Search the private working directory for GGML's runtime plugins.
        data=dst.read_bytes()
        old = str((brew/'ggml/libexec').resolve()).encode()+b'\0'
        if data.count(old)!=1:
            raise RuntimeError('Unexpected GGML plugin directory. Check the installed build.')
        # Preserve the length expected by the compiled path constructor.
        relative = (b'./' * len(old))[:len(old)-1] + b'\0'
        dst.write_bytes(data.replace(old,relative))
    lines=subprocess.check_output(['otool','-L',src],text=True).splitlines()[1:]
    for line in lines[1:] if src.name.endswith('.dylib') else lines:
        ref=line.strip().split(' (compatibility')[0]
        if ref.startswith(('/System/', '/usr/lib/')):
            continue
        name=Path(ref).name
        dep=next((lib/name for lib in libs if (lib/name).is_file()),None)
        if not dep:
            raise RuntimeError(ref)
        todo.append(dep)
        args.extend(['-change',ref,'@loader_path/'+name])
    if args:
        subprocess.run(['install_name_tool',*args,dst],check=True)
    subprocess.run(['codesign','--force','--sign','-',dst],check=True)
for name in ['llama.cpp','ggml','openssl@4','libomp']:
    license=next((brew/name).glob('LICENSE*'))
    shutil.copyfile(license,dest/(name+'-LICENSE.txt'))
print('Bundled',len(seen),'files')
