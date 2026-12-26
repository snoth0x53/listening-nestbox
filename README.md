# The Listening Nest Box

A camera and a microphone in an ordinary tit nest box, a Raspberry Pi 5 that watches both, and a phone that buzzes when somebody moves in. Everything runs at home. Apart from a weather request with a rough location, the only thing that leaves the house is one picture per visit, published by the box itself, and that can be switched off in a single line.

**Read the project page:** https://snoth0x53.github.io/listening-nestbox/

## What it does

- **Sees** into the box with an infrared-sensitive camera (Camera Module 3 Wide NoIR) and a small 850 nm IR light.
- **Listens** outside with a USB microphone and names the birds that sing nearby ([BirdNET-Pi](https://github.com/Nachtzuster/BirdNET-Pi)).
- **Notices** movement in the box, checks it with a small object-detection model (YOLOv8n, trained on pictures from this box since November, with a second class for insects since December) and tells Home Assistant.
- **Tells me** with a push message, a "bird present" tile on the dashboard and a live picture on iPhone and Apple TV.
- **Files a report** after each visit on Mastodon ([@Nest_Box_incident_Desk](https://mastodon.social/@Nest_Box_incident_Desk)). Optional: `MASTODON = False` in `watch.py` and nothing is published.

## What is in this repository

| File | Content |
|---|---|
| `index.html` and the other `.html` files | The project page: overview, hardware, live stream, bird sounds, detection, Home Assistant, results |
| `watch.py` | The motion and bird-detection script that runs on the Pi |
| `style.css`, `img/` | Styling and photos of the page |
| `data/visits.json` | The visit diary as data, used for the charts on the visits page |
| `audio/` | Sound samples for the bird sounds page |

The page is plain HTML and CSS: no build step, no tracking, no cookies, no external scripts or fonts. To look at it locally:

```
python3 -m http.server 8000
```

then open http://localhost:8000.

## Privacy and safety

- The camera stream stays inside the home network. Do not forward ports to it.
- The script switches off usage statistics of the libraries it uses.
- Keep the Home Assistant webhook address secret (put it in a service drop-in file, never in the script).
- Mains voltage outdoors belongs in the hands of a qualified electrician.

## Licence

- **Code and configuration** (`watch.py` and the snippets on the pages): MIT licence, see `LICENSE`. Use, change and share freely.
- **Texts and photos:** copyright 2026 snoth0x53, all rights reserved. Please do not copy them. You are very welcome to build the project yourself and to link to the page.
- Software used keeps its own licences: BirdNET-Pi (Nachtzuster fork) and the BirdNET models, Ultralytics YOLOv8, MediaMTX, Home Assistant. Check them before any commercial use.

## Contact

birdsarentreal@mailbox.org
