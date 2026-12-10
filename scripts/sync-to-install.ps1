<#
.SYNOPSIS
  把仓库里的 Python Agent / 任务 / 资源同步到已安装的 MaaPetit 目录，免去 CI 重新打包。

.DESCRIPTION
  只改了 agent/、tasks/、resource/、options/、interface.json 时使用。
  改了 client/（前端界面，例如星球路线工作台）仍然需要运行 GitHub Actions
  的 "Build Custom Windows x64" 重新打包。
  不会删除安装目录里的任何文件，也不会碰 config/、debug/、cache/。
  同步前请先关闭 MaaPetit。

.EXAMPLE
  .\scripts\sync-to-install.ps1 -InstallDir "C:\Users\阿树\Desktop\MaaPetit-Windows-x64\MaaPetit-v0.2.3-win-x86_64"
#>
param(
  [Parameter(Mandatory = $true)]
  [string]$InstallDir
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot

if (-not (Test-Path -LiteralPath (Join-Path $InstallDir 'MaaPetit.exe'))) {
  throw "未在 $InstallDir 找到 MaaPetit.exe，请确认安装目录。"
}
if (Get-Process -Name 'MaaPetit' -ErrorAction SilentlyContinue) {
  throw '检测到 MaaPetit 正在运行，请先关闭后再同步。'
}

foreach ($dir in @('agent', 'tasks', 'resource', 'options')) {
  $src = Join-Path $repo $dir
  $dst = Join-Path $InstallDir $dir
  # /E 复制子目录；/XD 排除缓存；/NFL /NDL 精简输出。不使用 /MIR，避免删除安装目录文件。
  robocopy $src $dst /E /XD __pycache__ /NFL /NDL /NJH /NP | Out-Null
  if ($LASTEXITCODE -ge 8) { throw "robocopy $dir 失败（退出码 $LASTEXITCODE）" }
  Write-Host "已同步 $dir"
}
Copy-Item -LiteralPath (Join-Path $repo 'interface.json') -Destination $InstallDir -Force
Write-Host '已同步 interface.json'

# 清理旧字节码，确保 Python 读取新源码
Get-ChildItem -LiteralPath (Join-Path $InstallDir 'agent') -Recurse -Directory -Filter '__pycache__' |
  Remove-Item -Recurse -Force -ErrorAction SilentlyContinue

Write-Host '同步完成，重新打开 MaaPetit 即可生效。'
exit 0
