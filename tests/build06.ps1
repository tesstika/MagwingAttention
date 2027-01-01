# SPDX-License-Identifier: Apache-2.0
param([string]$Build='build06', [int]$Tau=-1, [int]$Warp=1, [string]$Arch='89', [switch]$CoreOnly,
      [string]$Ninja='ninja', [string]$Python='python')
$ErrorActionPreference='Stop'
$BuildArgs=@('-S','.', '-B',$Build,'-G','Ninja','-DCMAKE_BUILD_TYPE=Release',
 "-DCMAKE_MAKE_PROGRAM=$((Get-Command $Ninja -CommandType Application).Source)",
 "-DMW_CUDA_ARCHS=$Arch","-DMW_LAZY_TAU=$Tau","-DMW_LAZY_WARP=$Warp")
if($CoreOnly) { $BuildArgs+='-DBUILD_TESTING=OFF' } else {
 $BuildArgs+=@('-DMW_TORCH=ON',"-DPython3_EXECUTABLE=$((Get-Command $Python -CommandType Application).Source)")
}
cmake @BuildArgs
if($LASTEXITCODE) { throw 'configure failed' }
cmake --build $Build -j 2
if($LASTEXITCODE) { throw 'build failed' }
