# Photo Atlas sul miniPC Linux

Questa configurazione serve la galleria su loopback. Il processo web può aggiornare il catalogo ma vede gli originali in sola lettura. Il cestino degli originali richiede accesso in scrittura, quindi in questa configurazione usa **Hide**. Il servizio non esegue scansioni o pulizie automatiche.

## Preparazione

1. Installa Python di sistema 3.11 o successivo, uv, ffmpeg e ffprobe. Usa un utente di sistema dedicato chiamato photo-atlas, con gruppo omonimo. Concedigli accesso in lettura alle foto e in scrittura a /var/lib/photo-atlas. Il codice in /opt/photo-atlas e il suo ambiente virtuale devono essere leggibili ed eseguibili da questo utente. Evita interpreti sotto /home perché il servizio usa ProtectHome.
2. Monta il volume per UUID in /srv/photos. Sul disco corretto crea una sola volta il file .atlas-volume contenente la riga photo-atlas-primary. Non crearlo automaticamente all'avvio. Se cambi questi percorsi o il contenuto aggiorna anche deploy/photo-atlas.service e le variabili sotto.
3. Dalla radice del clone usa `uv sync --locked --extra heic --no-dev --python /usr/bin/python3`. Mantieni l'ambiente in questo percorso. Conserva una copia separata degli originali. Per la prima prova usa un sottoinsieme copiato, con JPEG, HEIC, MOV e scatti con dati EXIF mancanti.

## Importazione

Esegui i comandi come utente del servizio dalla radice del clone. Prima di ogni passaggio verifica il codice di uscita e il riepilogo.

~~~sh
export PHOTO_ATLAS_HOME=/var/lib/photo-atlas
export PHOTO_ATLAS_VOLUME_MARKER=/srv/photos/.atlas-volume
export PHOTO_ATLAS_VOLUME_ID=photo-atlas-primary
export PATH="/opt/photo-atlas/.venv/bin:$PATH"
photo-atlas doctor --download
photo-atlas doctor
photo-atlas index /srv/photos --workers 1 --embed
photo-atlas stats
photo-atlas cluster
~~~

doctor controlla la presenza dei modelli predefiniti e la coerenza SQLite se esiste un catalogo. Non esegue inferenza. Il primo comando può scaricare i modelli, il secondo è offline. Prova anche una ricerca per testo e una per persona. Confronta 1, 2 e 4 worker su copie identiche con home separate. Controlla temperatura, swap, foto/minuto e reattività. Non usare la home della demo per l'archivio.

Una scansione con file falliti esce con 1, scrive index_errors.log e salta la pulizia. Un file sostituito allo stesso percorso genera un conflitto. Prima di usare --recompute conserva un backup e verifica il file. La sostituzione crea un nuovo ID senza trasferire nomi e preferiti. Per cambiare modello semantico usa `photo-atlas embed --recompute --accept-model-change` con tutti i dischi online e spazio temporaneo disponibile. Per un nuovo modello facciale crea un catalogo separato.

## Avvio

Installa il file di unità come amministratore dopo aver verificato percorsi e permessi.

~~~sh
sudo install -m 0644 deploy/photo-atlas.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now photo-atlas.service
sudo systemctl status photo-atlas.service
~~~

Apri http://127.0.0.1:8000. Da un altro computer usa `ssh -N -L 8000:127.0.0.1:8000 utente@miniPC` con un account SSH autorizzato. Su telefono usa un tunnel SSH oppure un proxy HTTPS autenticato che protegga anche /api e inoltri Host e Origin in modo coerente. Non esporre direttamente la porta 8000 alla LAN. Il server non fornisce autenticazione.

## Backup e migrazione

- `photo-atlas backup /mnt/backup/atlas-2026-01-01.db` crea uno snapshot SQLite verificato e rifiuta nomi già esistenti. Usa ogni volta un nome nuovo su un dispositivo diverso. Mantieni separatamente foto, cestino con manifest e home completa a processi fermi. Proteggi anche il backup, che contiene posizioni e dati biometrici.
- Per provare il ripristino ferma gli scrittori e ripristina in una home di prova vuota, senza vecchi file WAL o SHM. Copia lo snapshot come atlas.db. Verifica doctor, conteggi, preferiti, nomi e anteprime. I percorsi di miniature e ritagli sono assoluti. Mantieni la stessa posizione della home sul nuovo sistema per riutilizzarli.
- Dopo aver copiato le foto in un'altra radice, esegui `photo-atlas relocate /vecchio/percorso /srv/photos` per verificare tutti i contenuti. Ripeti con --apply per aggiornare i percorsi in una transazione. Il comando non cambia i file. Riguarda alberi con la stessa struttura relativa sullo stesso tipo di sistema operativo.
- Simula l'assenza del disco solo su copie. Verifica che il servizio e la pulizia si fermino senza il marcatore. Evita prune --force finché non hai verificato tutte le radici.
