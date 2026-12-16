<#
.SYNOPSIS
Reiniciar el historial local sin eliminar codigo, datos, entorno ni resultados batch.
.EXAMPLE
.\reset-mlflow.ps1 -WhatIf
#>
[CmdletBinding(SupportsShouldProcess = $true, ConfirmImpact = 'High')]
param()

$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath $PSScriptRoot).Path
foreach ($marker in @('Pipfile', 'src/supervised/train_iris.py', 'src/clustering/train_cluster.py')) {
    if (-not (Test-Path -LiteralPath (Join-Path $projectRoot $marker) -PathType Leaf)) {
        throw 'No se reconoce el proyecto. No se elimina nada.'
    }
}
$targets = @()
foreach ($name in @('mlflow.db', 'mlflow.db-wal', 'mlflow.db-shm', 'mlflow.db-journal', 'artifacts')) {
    $candidate = [System.IO.Path]::GetFullPath((Join-Path $projectRoot $name))
    if ([System.IO.Path]::GetDirectoryName($candidate) -ne $projectRoot) {
        throw "Destino fuera del proyecto: $candidate"
    }
    if (Test-Path -LiteralPath $candidate) {
        $item = Get-Item -LiteralPath $candidate -Force
        if ($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) {
            throw "Se rechaza un enlace: $candidate"
        }
        if ($name -eq 'artifacts') {
            if (-not $item.PSIsContainer) { throw 'artifacts debe ser una carpeta.' }
            foreach ($child in Get-ChildItem -LiteralPath $candidate -Recurse -Force) {
                if ($child.Attributes -band [System.IO.FileAttributes]::ReparsePoint) {
                    throw "Se rechaza un enlace interno: $($child.FullName)"
                }
            }
        } elseif ($item.PSIsContainer) {
            throw "Se esperaba un archivo SQLite: $candidate"
        }
        $targets += $candidate
    }
}
if ($targets.Count -eq 0) {
    Write-Host 'No hay historial local que eliminar.'
    return
}
Write-Host 'Deten los servicios y entrenamientos antes de continuar.'
Write-Host 'Solo se reinicia la configuracion local predeterminada. outputs/ se conserva.'
if ($PSCmdlet.ShouldProcess(($targets -join ', '), 'Eliminar historial y modelos locales de MLflow')) {
    foreach ($target in $targets) {
        # Todos los destinos absolutos se verifican antes de cualquier borrado.
        if ([System.IO.Path]::GetFileName($target) -eq 'artifacts') {
            Remove-Item -LiteralPath $target -Recurse -Force
        } else {
            Remove-Item -LiteralPath $target -Force
        }
    }
    Write-Host 'Historial local reiniciado.'
}
