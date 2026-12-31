param([Parameter(Mandatory)][string]$Dll, [string]$Adapter)
$ErrorActionPreference = 'Stop'
$Output = dumpbin /nologo /imports /exports $Dll
if ($LASTEXITCODE) { throw 'dumpbin failed' }
$Imports = @($Output | ForEach-Object {
    if ($_ -match '^\s+([^\s]+\.dll)\s*$') { $Matches[1] }
})
$Exports = @($Output | ForEach-Object {
    if ($_ -match '^\s+\d+\s+[0-9A-F]+\s+[0-9A-F]+\s+(\S+)') { $Matches[1] }
})
$Expected = @('mw_abi_version','mw_create_plan_v1','mw_destroy_plan_v1','mw_run_v1','mw_kv_sizes_v1','mw_prepare_kv_v1','mw_run_prepacked_v1','mw_run_rotary_v1','magwing_attn_block_sparse_create','magwing_attn_block_sparse_forward','magwing_attn_block_sparse_destroy')
if (Compare-Object -CaseSensitive $Expected $Exports) { throw "Unexpected exports $Exports" }
for ($Index=0; $Index -lt $Expected.Count; ++$Index) {
    $Ordinal = $Index + 1
    $Symbol = $Expected[$Index]
    if (!($Output -cmatch "^\s+$Ordinal\s+[0-9A-F]+\s+[0-9A-F]+\s+$Symbol\s*$")) {
        throw "Unexpected ordinal for $Symbol"
    }
}
if ($Imports.Count -ne 1 -or $Imports[0] -ne "KERNEL32.dll") { throw "Unexpected imports $Imports" }
Write-Output "Direct imports $Imports"
Write-Output "Exports $Exports"

if ($Adapter) {
    $Details = dumpbin /nologo /imports $Adapter
    if ($LASTEXITCODE) { throw 'adapter dumpbin failed' }
    $Modules = @()
    $Stable = @()
    foreach ($Line in $Details) {
        if ($Line -match '^\s+([^\s]+\.dll)\s*$') {
            $ModuleName = $Matches[1]
            $Modules += $ModuleName
            if ($ModuleName -notmatch '^(python3|torch_cpu|KERNEL32|MSVCP140|VCRUNTIME140(_1)?|api-ms-win-crt-[\w-]+)\.dll$') {
                throw "Unexpected adapter dependency $ModuleName"
            }
        } elseif ($ModuleName -eq 'torch_cpu.dll' -and $Line -match '^\s+[A-F0-9]+\s+(\S+)\s*$') {
            if ($Matches[1] -notlike 'aoti_torch_*' -and $Matches[1] -notlike 'torch_*') {
                throw "Unexpected Torch symbol $Line"
            }
            $Stable += $Line
        }
    }
    if ($Modules -notcontains 'python3.dll' -or !$Stable.Count) { throw 'Missing ABI imports' }
    Write-Output "Adapter imports $Modules"
    Write-Output "$($Stable.Count) Torch C imports"
}
