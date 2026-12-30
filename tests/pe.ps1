param([Parameter(Mandatory)][string]$Dll)
$ErrorActionPreference = 'Stop'
$Output = dumpbin /nologo /imports /exports $Dll
if ($LASTEXITCODE) { throw 'dumpbin failed' }
$Imports = @($Output | ForEach-Object {
    if ($_ -match '^\s+([^\s]+\.dll)\s*$') { $Matches[1] }
})
$Exports = @($Output | ForEach-Object {
    if ($_ -match '^\s+\d+\s+[0-9A-F]+\s+[0-9A-F]+\s+(\S+)') { $Matches[1] }
})
$Expected = @('mw_abi_version','mw_create_plan_v1','mw_destroy_plan_v1','mw_run_v1')
if (Compare-Object -CaseSensitive $Expected $Exports) { throw "Unexpected exports $Exports" }
if ($Imports -notcontains 'kernel32.dll') { throw 'Missing KERNEL32 import' }
foreach ($Name in $Imports) {
    if ($Name -notmatch '^(kernel32|nvcuda|cudart64_[0-9]+)\.dll$') {
        throw "Unexpected dependency $Name"
    }
}
Write-Output "Direct imports $Imports"
Write-Output "Exports $Exports"
