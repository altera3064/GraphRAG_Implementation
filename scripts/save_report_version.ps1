param(
    [string]$ReportPath = "C:\Users\Doohee Cho\Desktop\github\graphrag\workspace\reports\graphrag_professor_report.html",
    [string]$Tag = "manual"
)

$ErrorActionPreference = "Stop"

if (!(Test-Path -LiteralPath $ReportPath)) {
    throw "Report file not found: $ReportPath"
}

$reportsDir = Split-Path -Path $ReportPath -Parent
$versionsDir = Join-Path $reportsDir "versions"
$logPath = Join-Path $versionsDir "VERSION_LOG.md"

if (!(Test-Path -LiteralPath $versionsDir)) {
    New-Item -ItemType Directory -Path $versionsDir | Out-Null
}

$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$reportName = [System.IO.Path]::GetFileNameWithoutExtension($ReportPath)
$reportExt = [System.IO.Path]::GetExtension($ReportPath)
$versionFileName = "{0}_{1}_{2}{3}" -f $reportName, $timestamp, $Tag, $reportExt
$versionPath = Join-Path $versionsDir $versionFileName

Copy-Item -LiteralPath $ReportPath -Destination $versionPath -Force

if (!(Test-Path -LiteralPath $logPath)) {
    @"
# Report Version Log

| Timestamp | Tag | File |
|---|---|---|
"@ | Set-Content -LiteralPath $logPath -Encoding UTF8
}

$row = "| $timestamp | $Tag | $versionFileName |"
Add-Content -LiteralPath $logPath -Value $row -Encoding UTF8

Write-Output "Saved: $versionPath"
Write-Output "Logged: $logPath"
