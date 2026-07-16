# Real-time Distributed Audio Input System

**Project Code:** 25CS195  
**Project Title:**  Real-time Multi-Speaker Speech Transcription and Translation System with Distributed Audio Preprocessing   
**Student Name:** Luy Tsz Wo Mark  
**Student ID:** 57851770  

## Description
This system uses 3 smartphones as distributed microphones to capture audio over a local network. The server receives audio streams via WebSocket and applies beamforming algorithms (Delay-and-Sum and MVDR) to enhance speech from specified speaker directions in real time.

## Requirements
- Environment: Python 3.13.2 
- 3 smart devices with web browser that supports mannual security override
- All devices must be connected to the same Wi-fi network

## Set up
### 1. Install dependencies
run `pip install -r requirements.txt`

### 2. Generate SSL certificate

Find your local IP address:
- Windows: run `ipconfig` in terminal, look for IPv4 Address
- Mac/Linux: run `ifconfig` or `ip addr`

Run `generateCertificate.py`  
Follow the prompts to enter your IP address and certificate validity.

### 3. Trust the certificate on each phone

Open `https://<your-ip>:8080/phone` on each phone's browser.  
A security warning will appear because the certificate is self-signed.  
Tap "Advanced" and "Proceed anyway".

### 4. Run the server
run `server.py` to start the server,

## Usage   
1\. Open `https://<your-ip>:8080/` on your computer for the configration page  
2\. Open `https://<your-ip>:8080/phone` on each of the 3 phones  
3\. Configure phone positions and speaker directions on the configration page  
4\. Select a unique Phone ID (0, 1, 2) on each phone and start streaming  
5\. Start a live session

## Output
Live session results are saved to `liveOutput/<session_name>/` including:
- Raw audio WAV files from each device
- Processed WAV files for each beamforming method
- `best/` folder containing the best output per speaker per chunk
- `chunk_log.json` with SNR metrics and method comparisons