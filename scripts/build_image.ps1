# 构建比赛 Harness 镜像并导出 docker save 的单个未压缩 tar（linux/amd64）
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root

$tag = if ($args.Count -ge 1) { $args[0] } else { "industrial-harness:1.0" }
$tar = if ($args.Count -ge 2) { $args[1] } else { "industrial-harness-1.0-linux-amd64.tar" }

docker build --platform linux/amd64 -t $tag .
if ($LASTEXITCODE -ne 0) { throw "docker build 失败" }

docker image inspect --format '{{.Id}} {{.Os}}/{{.Architecture}}' $tag
if ($LASTEXITCODE -ne 0) { throw "镜像校验失败" }

docker save -o $tar $tag
if ($LASTEXITCODE -ne 0) { throw "docker save 失败" }

$size = (Get-Item $tar).Length / 1MB
Write-Host ("OK image={0} tar={1} ({2:N1} MB)" -f $tag, (Join-Path $root $tar), $size)
