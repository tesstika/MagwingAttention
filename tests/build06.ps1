param([string]$Build='build06', [int]$Tau=-1, [int]$Warp=1, [string]$Arch='89', [switch]$CoreOnly)
$ErrorActionPreference='Stop'
$Compiler='C:/Development/msvc/VC/Tools/MSVC/14.53.36919'
$Sdk='C:/Development/msvc/Windows Kits/10'
$Ver='10.0.28000.0'
$env:PATH="$Compiler/bin/Hostx64/x64;C:/Development/CUDA/bin;$Sdk/bin/$Ver/x64;"+$env:PATH
$env:INCLUDE="$Compiler/include;$Sdk/Include/$Ver/ucrt;$Sdk/Include/$Ver/shared;$Sdk/Include/$Ver/um"
$env:LIB="$Compiler/lib/x64;$Sdk/Lib/$Ver/ucrt/x64;$Sdk/Lib/$Ver/um/x64"
$BuildArgs=@('-S','.', '-B',$Build,'-G','Ninja','-DCMAKE_BUILD_TYPE=Release',
 '-DCMAKE_MAKE_PROGRAM=C:/Temp/mw-tools-ef6c79698dd6/ninja.exe',
 "-DMW_CUDA_ARCHS=$Arch","-DMW_LAZY_TAU=$Tau","-DMW_LAZY_WARP=$Warp")
if($CoreOnly) { $BuildArgs+='-DBUILD_TESTING=OFF' } else {
 $BuildArgs+=@('-DMW_TORCH=ON','-DPython3_EXECUTABLE=D:/Programming/Magwing/MagwingAttention/build04-env/Scripts/python.exe')
}
cmake @BuildArgs
if($LASTEXITCODE) { throw 'configure failed' }
cmake --build $Build -j 2
if($LASTEXITCODE) { throw 'build failed' }
