@echo off
title Cerrar ChessOpus
powershell -NoProfile -Command "foreach ($port in 5000,5001) { try { $info = Invoke-RestMethod ('http://127.0.0.1:' + $port + '/api/clone') -TimeoutSec 2; if ($info.application -eq 'ChessOpus' -and $info.player -eq 'nk_martin') { Get-NetTCPConnection -LocalPort $port -State Listen | Select-Object -ExpandProperty OwningProcess -Unique | ForEach-Object { Stop-Process -Id $_ }; 'ChessOpus cerrado.'; exit } } catch {} }; 'El clon de nk_martin no estaba abierto.'"
ping -n 3 127.0.0.1 >nul
