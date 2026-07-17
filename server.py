import numpy as np
from datetime import datetime
import json
import asyncio
import os
import time
import traceback
import ssl
from scipy.io import wavfile
from aiohttp import web, WSMsgType
from beamforming import alignChannels, DelayAndSumBeamformer, MVDRBeamformer, sampleRate, detectSpeechActivity, computeSNRFromVAD

liveDir = "liveOutput"
os.makedirs(liveDir, exist_ok=True)

connectedPhones = {}
phonePacketCounts = [0, 0, 0]
tPhonesLastSeen = [0.0, 0.0, 0.0]

phonePositions = [(0.0, 0.0), (0.0, 0.0), (0.0, 0.0)]
speakerDirections = {"Speaker A": 0, "Speaker B": 0}

isLive = False
livePhase = None
liveSessionName = ""
chunkDuration = 3.0
calibration_Duration = 5.0
tCalibrationStart = 0.0
liveBuffers = [[], [], []]
liveActivePhones = []
liveMvdr = None
liveDas = None
liveChunkCounter = 0
liveOutputRir = ""
liveTask = None
liveChunkLog = []
liveMethodWins = {}

def outputNormalizedAudio(audio):
    loudestPoint = np.max(np.abs(audio))

    if loudestPoint > 1e-10: #if not silent
        return audio * (0.9 / loudestPoint)
    return audio

def outputNormalizedAudioMVDR(audio):
    
    avgVolume = np.sqrt(np.mean(audio ** 2)) # RMS

    if avgVolume > 1e-10: #if not silent

        noiseCeiling = max(np.percentile(np.abs(audio), 99.5), 4.0 * avgVolume)   #find and remove extreme noise spikes
        audio = np.clip(audio, -noiseCeiling, noiseCeiling)
        
        avgVolume = np.sqrt(np.mean(audio ** 2))
        if avgVolume > 1e-10:
            audio = audio * (0.1 / avgVolume)  # match the audio to the average volume

            return outputNormalizedAudio(audio)
        
    return audio

def findClosestPhoneId (directionDegree, micPositions):

    centerX = np.mean([p[0] for p in micPositions])
    centerY = np.mean([p[1] for p in micPositions])

    theta = np.radians(directionDegree) #convert to 2d vector
    directionX = np.cos(theta)
    directionY = np.sin(theta)

    closestPhoneId, maxProjection = 0, -np.inf
    for phoneId, (phoneX, phoneY) in enumerate(micPositions):
        projection = (phoneX - centerX) * directionX + (phoneY - centerY) * directionY

        if projection > maxProjection:
            maxProjection = projection
            closestPhoneId = phoneId

    return closestPhoneId

async def handlePhonesWebsockets(request):
    webSocket = web.WebSocketResponse()
    await webSocket.prepare(request)

    phoneId = None
    try:
        async for msg in webSocket:
            if msg.type == WSMsgType.TEXT:
                data = json.loads(msg.data)
                if data.get("type") == "identify":
                    phoneId = data["phone_id"]
                    connectedPhones[phoneId] = webSocket
                    print(f"[Phone {phoneId}] Connected")
            elif msg.type == WSMsgType.BINARY:
                pid = msg.data[0] #first byte is phoneId
                audio = np.frombuffer(msg.data[5:], dtype=np.int16) # get audio from packet, first byte phoneId 4 byte seqNum rest is audio
                phonePacketCounts[pid] += 1
                tPhonesLastSeen[pid] = time.time()
                if isLive:
                    liveBuffers[pid].append(audio.copy())
            elif msg.type in (WSMsgType.ERROR, WSMsgType.CLOSE):
                break
    except Exception as err:
        print(f"[Phone {phoneId}] Error: {err}")
    finally:
        if phoneId is not None and phoneId in connectedPhones: #handle disconnection
            del connectedPhones[phoneId]
            print(f"[Phone {phoneId}] Disconnected")
    return webSocket

def saveWav(filepath, audio):
    wavfile.write(filepath, sampleRate, (audio * 32767).astype(np.int16))

async def liveProcessingLoop():
    global isLive, livePhase, liveSessionName, liveChunkDuration, liveCalibrationDuration, liveCalibrationStart, liveBuffers, liveChunkCounter, liveOutputDir, liveTask, liveChunkLog, liveMethodWins, liveActivePhones, liveMvdr, liveDas

    try:
        await asyncio.sleep(liveCalibrationDuration)
        if not isLive: return
        if not all(liveBuffers): return # check if all liveBuffers have int16 data from different phones before proceed, also checked 3 phones

        print(f"[Live] Calibrating for ({liveCalibrationDuration}s)...")
        calibrationBuffers = liveBuffers
        liveBuffers = [[], [], []]
        liveActivePhones = []
        channels = []
        tLiveStart = time.time()

        for i in range(3):
            if calibrationBuffers[i]:
                audio = np.concatenate(calibrationBuffers[i]) 
                channels.append(audio.astype(np.float64) / 32768.0) #int16 to float64 for later processing
                liveActivePhones.append(i)

        aligned, delays = alignChannels(channels)
        calibrationMatrix = np.column_stack(aligned)

        channelOffsetInSamples = []
        for delay in delays:
            sampleIndex = int(round(delay* sampleRate)) # use delay to retrace sample delay of each channel before trimming
            channelOffsetInSamples.append(sampleIndex) 

        first = min(channelOffsetInSamples) # find the first one (fastest phone's audio) as anchor
    
        samplesTrimedInFront = []
        for offset in channelOffsetInSamples:
            samplesTrimedInFront.append(offset - first) 

        liveDas = DelayAndSumBeamformer(phonePositions)
        liveMvdr = MVDRBeamformer(phonePositions)
        liveMvdr.estimateNoise(calibrationMatrix)
        
        livePhase = "streaming"
        liveChunkCounter = 0
        liveChunkLog = []
        liveMethodWins = {speaker: {"Closest": 0, "DAS": 0, "MVDR": 0} for speaker in speakerDirections}
        print(f"[Live] Streaming started (phones {liveActivePhones}, chunk={liveChunkDuration}s)")

        nextTick = tLiveStart + liveChunkDuration

        while isLive and livePhase == "streaming":
            now = time.time()
            delay = max(0.05, nextTick - now)
            await asyncio.sleep(delay)
            if not isLive:
                break
            now = time.time()
            if now > nextTick + liveChunkDuration:
                nextTick = now + liveChunkDuration
            else:
                nextTick += liveChunkDuration

            tBufferSwap = time.time()
            chunkBuffers = liveBuffers
            liveBuffers = [[], [], []]
            chunkIdx = liveChunkCounter

            rawAudio = []
            skip = False
            for phoneId in liveActivePhones:
                if chunkBuffers[phoneId]:
                    a = np.concatenate(chunkBuffers[phoneId])
                    rawAudio.append(a.astype(np.float64) / 32768.0)
                else:
                    skip = True #skip chunk if missing
                    break
            if skip:
                liveChunkCounter += 1
                continue

            alignedChannels = [ch[samplesTrimedInFront[i]:] for i, ch in enumerate(rawAudio)]
            minSampleLength = min(len(channel) for channel in alignedChannels)
            if minSampleLength < 2048:
                liveChunkCounter += 1
                continue
            alignedChannels = [c[:minSampleLength] for c in alignedChannels]
            audioMatrix = np.column_stack(alignedChannels)

            for idx, phoneId in enumerate(liveActivePhones):
                saveWav(os.path.join(liveOutputDir, f"chunk_{chunkIdx}_phone{phoneId}_raw.wav"), audioMatrix[:, idx].copy())

            liveMvdr.estimateNoise(audioMatrix)

            chunkInfo = {
                "chunk": chunkIdx,
                "timestamp": time.time(),
                "duration_s": round(minSampleLength / sampleRate, 2),
                "speakers": {},
            }

            speakerResults = {}
            for speaker, direction in speakerDirections.items():
                formatedSpeakerName = speaker.replace(" ", "_").lower()
                prefix = f"chunk_{chunkIdx}_{formatedSpeakerName}"
                closestPhoneId = findClosestPhoneId(direction, phonePositions)

                closestAudio = outputNormalizedAudio(audioMatrix[:, closestPhoneId].copy())
                dasAudio = outputNormalizedAudio(liveDas.beamform(audioMatrix, direction))
                mvdrAudio = outputNormalizedAudioMVDR(liveMvdr.beamform(audioMatrix, direction))

                speechPercentage, vadLabels = detectSpeechActivity(closestAudio)

                snrClosest = computeSNRFromVAD(closestAudio, vadLabels)
                snrDAS = computeSNRFromVAD(dasAudio, vadLabels)
                snrMVDR = computeSNRFromVAD(mvdrAudio, vadLabels)

                snriDAS = round(snrDAS - snrClosest, 2)
                snriMVDR = round(snrMVDR - snrClosest, 2)

                fileNameDAS = f"{prefix}_das.wav"
                fileNameMVDR = f"{prefix}_mvdr.wav"
                fileNameClosest = f"{prefix}_closest_phone{closestPhoneId}.wav"

                saveWav(os.path.join(liveOutputDir, fileNameClosest), closestAudio)
                saveWav(os.path.join(liveOutputDir, fileNameDAS), dasAudio)
                saveWav(os.path.join(liveOutputDir, fileNameMVDR), mvdrAudio)

                bestDir = os.path.join(liveOutputDir, "best")
                os.makedirs(bestDir, exist_ok=True)

                bestMethod = "Closest"
                if snriDAS >= snriMVDR and snriDAS > 0:
                    bestMethod = "DAS"
                    saveWav(os.path.join(bestDir, fileNameDAS.replace(".wav", "_best.wav")), dasAudio)
                elif snriMVDR > snriDAS and snriMVDR > 0:
                    bestMethod = "MVDR"
                    saveWav(os.path.join(bestDir, fileNameMVDR.replace(".wav", "_best.wav")), mvdrAudio)
                else:
                    saveWav(os.path.join(bestDir, fileNameClosest.replace(".wav", "_best.wav")), closestAudio)

                isActive = speechPercentage > 10.0
                bestAudioCount = {"Closest": closestAudio, "DAS": dasAudio, "MVDR": mvdrAudio}

                speakerResults[speaker] = {
                    "best_method": bestMethod,
                    "best_audio": bestAudioCount[bestMethod],
                    "scores": {"Closest": 0.0, "DAS": snriDAS, "MVDR": snriMVDR},
                    "is_active": isActive,
                    "closest_phone": closestPhoneId,
                }
                chunkInfo["speakers"][speaker] = {
                    "best": bestMethod,
                    "scores": {"Closest": 0.0, "DAS": snriDAS, "MVDR": snriMVDR},
                    "active": isActive,
                    "closest_phone": closestPhoneId,
                    "speech_pct": round(speechPercentage, 1),
                    "snr_closest_db": round(snrClosest, 2),
                    "snr_das_db": round(snrDAS, 2),
                    "snr_mvdr_db": round(snrMVDR, 2),
                    "snri_das_db": snriDAS,
                    "snri_mvdr_db": snriMVDR,
                }
                liveMethodWins[speaker][bestMethod] += 1

            activeSpeakers = [n for n, r in speakerResults.items() if r["is_active"]]
            overlapped = len(activeSpeakers) > 1
            chunkInfo["active_speakers"] = activeSpeakers
            chunkInfo["overlap"] = overlapped

            for speaker in activeSpeakers:
                result = speakerResults[speaker]
                formatedSpeakerName = speaker.replace(" ", "_").lower()
                bestAudioChunkFileName = f"chunk_{chunkIdx}_{formatedSpeakerName}_{result['best_method'].lower()}"
                if result["best_method"] == "Closest":
                    bestAudioChunkFileName = f"chunk_{chunkIdx}_{formatedSpeakerName}_closest_p{result['closest_phone']}"
                chunkInfo["speakers"][speaker]["best_wav"] = bestAudioChunkFileName + ".wav"

            totalMs = (time.time() - tBufferSwap) * 1000
            chunkInfo["elapsed_s"] = round(time.time() - liveCalibrationStart, 1)
            chunkInfo["processing_ms"] = round(totalMs)

            liveChunkLog.append(chunkInfo)
            liveChunkCounter += 1

    except asyncio.CancelledError:
        print("[Live] Stopped")
    except Exception as e:
        print(f"[Live] ERROR: {e}")
        traceback.print_exc()
    finally:
        if liveChunkLog and liveOutputDir:
            logPath = os.path.join(liveOutputDir, "chunk_log.json")
            with open(logPath, "w") as f:
                json.dump({
                    "session": liveSessionName,
                    "total_chunks": len(liveChunkLog),
                    "method_wins": liveMethodWins,
                    "speaker_directions": speakerDirections,
                    "phone_positions": [list(p) for p in phonePositions],
                    "active_phones": liveActivePhones,
                    "chunks": liveChunkLog,
                }, f, indent=2)
            print(f"[Live] Report saved → {logPath}")
        isLive = False
        livePhase = None

async def handleStatus(request):
    now = time.time()
    activePhonesId = [i for i in range(3) if now - tPhonesLastSeen[i] < 3.0]
    liveInfo = None
    if isLive:
        liveInfo = {
            "session_name": liveSessionName,
            "phase": livePhase,
            "chunk_counter": liveChunkCounter,
            "elapsed_seconds": round(now - liveCalibrationStart, 1),
            "active_phones": liveActivePhones,
            "chunks": liveChunkLog,
        }
    return web.json_response({
        "phones_connected": list(connectedPhones.keys()),
        "phones_active": activePhonesId,
        "packets_total": phonePacketCounts,
        "is_live": isLive,
        "liveInfo": liveInfo,
    })


async def handleSaveConfig(request):
    global phonePositions, speakerDirections
    data = await request.json()
    if "phone_positions" in data:
        phonePositions = [(p["x"], p["y"]) for p in data["phone_positions"]]
    if "speaker_Directions" in data:
        speakerDirections = data["speaker_directions"]
    print(f"Microphone Positions: {phonePositions}")
    print(f"Speaker Directions: {speakerDirections}")
    return web.json_response({"message": "Configuration saved"})

def initializeBeforeLive():
    global isLive, liveBuffers, liveChunkCounter ,liveCalibrationStart, livePhase, liveChunkLog, liveMethodWins

    isLive = True
    liveBuffers = [[], [], []]
    liveChunkCounter = 0
    liveCalibrationStart = time.time()
    livePhase = "calibrating"
    liveChunkLog = []
    liveMethodWins = {}

async def handleStartLive(request):
    global isLive, livePhase, liveSessionName, liveChunkDuration,liveCalibrationDuration, liveCalibrationStart, liveBuffers
    global liveChunkCounter, liveOutputDir, liveTask,liveChunkLog, liveMethodWins

    if len(connectedPhones) != 3:
        print("Please connect 3 devices before starting live streaming.")
        return web.json_response({"error": True, "message": "Please connect 3 devices before starting live streaming."})

    if isLive:
        return
    
    data = await request.json()
    liveSessionName = data.get("session_name")
    liveChunkDuration = float(data.get("chunk_duration"))
    liveCalibrationDuration = float(data.get("calibration_duration"))
    liveOutputDir = os.path.join(liveDir, liveSessionName)
    os.makedirs(liveOutputDir, exist_ok=True)

    initializeBeforeLive()

    meta = {
        "session_name": liveSessionName,
        "timestamp": datetime.now().isoformat(),
        "chunk_duration": liveChunkDuration,
        "calibration_duration": liveCalibrationDuration,
        "phone_positions": [list(p) for p in phonePositions],
        "speaker_directions": speakerDirections,
    }
    with open(os.path.join(liveOutputDir, "metadata.json"), "w") as file:
        json.dump(meta, file, indent=2)

    liveTask = asyncio.create_task(liveProcessingLoop())
    print(f"[Live] Session: {liveSessionName} STARTED")

    return web.json_response({"message": f"Live started: {liveSessionName}", "session_name": liveSessionName,})

async def handleStopLive(request):
    global isLive, livePhase, liveTask
    if not isLive:
        return
    
    isLive = False
    if liveTask and not liveTask.done():
        liveTask.cancel()
        try:
            await liveTask
        except asyncio.CancelledError:
            pass
    livePhase = None
    elapsed = time.time() - liveCalibrationStart
    return web.json_response({
        "message": "Live Stopped",
        "chunks_processed": liveChunkCounter,
        "elapsed_seconds": round(elapsed, 1),
    })

async def getAppHTML(request):
    return web.FileResponse("../../app.html")

async def getPhoneHTML(request):
    return web.FileResponse("../../phone.html")

async def getAudioProcessor(request):
    return web.FileResponse("../../pcmProcessor.js", headers={"Content-Type": "application/javascript"})


def createApp():
    app = web.Application()
    app.router.add_get("/", getAppHTML)
    app.router.add_get("/phone", getPhoneHTML)
    app.router.add_get("/ws/phone", handlePhonesWebsockets)
    app.router.add_get("/pcmProcessor.js", getAudioProcessor)
    app.router.add_get("/api/status", handleStatus)
    app.router.add_post("/api/config", handleSaveConfig)
    app.router.add_post("/api/live/start", handleStartLive)
    app.router.add_post("/api/live/stop", handleStopLive)
    return app

if __name__ == "__main__":

    app = createApp()
    sslContext = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    sslContext.load_cert_chain("certificate.pem", "key.pem")

    print("Beamforming Demo server is ready")
    print("App url:   https://<yourip>:8080/")
    print("Phone url: https://<yourip>:8080/phone")

    web.run_app(app, host="0.0.0.0", port=8080, ssl_context=sslContext)