import numpy as np
from scipy.io import wavfile
from scipy.signal import resample
from scipy import signal

speedSound = 343.0
sampleRate = 16000
maxDelaySeconds = 2

def estimateDelay(audioA, audioB): # GCC-PHAT

    minLength = min(len(audioA), len(audioB)) #make sure two audio have the same length first
    if len(audioA) > len(audioB):
        audioA = audioA[:minLength]
    else:
        audioB = audioB[:minLength]

    fftSize = int(2 ** np.ceil(np.log2(2*minLength)))
    fftA = np.fft.rfft(audioA, n=fftSize)  #get amplitude and phase info
    fftB = np.fft.rfft(audioB, n=fftSize)

    crossSpectrum = fftB * np.conj(fftA)

    magnitude = np.abs(crossSpectrum)
    nomalizedCrossSpec = crossSpectrum / (magnitude + 1e-10) #avoid division by zero

    correlation = np.fft.irfft(nomalizedCrossSpec)
    maxShiftSamples = min(int(maxDelaySeconds * sampleRate), fftSize // 2) # make sure in range

    negativeDelayRegion = correlation[-maxShiftSamples:] 
    positiveDelayRegion = correlation[:maxShiftSamples + 1]
    searchRegion = np.concatenate([negativeDelayRegion, positiveDelayRegion])

    peak = np.argmax(np.abs(searchRegion)) - maxShiftSamples

    return peak / sampleRate

def alignChannels(audioChannels):

    delays = [0.0]

    for i in range(1, 3):
        delay = estimateDelay(audioChannels[0], audioChannels[i])
        delays.append(delay)

    samples = []
    for delay in delays:
        samples.append(int(round(delay * sampleRate)))
    
    minSamples = min(samples) # avoid negative shifts
    shifts = []
    for sample in samples:
        shifts.append(sample - minSamples)

    aligned = []
    for i in range(3):
        currentChannel = audioChannels[i]
        shiftAmount = shifts[i]
        aligned.append(currentChannel[shiftAmount:]) #trim the front to align channels

    minLength = len(aligned[0])
    for channel in aligned:
        if len(channel) < minLength:
            minLength = len(channel)    #find min channel length
            
    sameAligned = []
    for channel in aligned:
        sameAligned.append(channel[:minLength]) #trim to make all channels have the same length

    return sameAligned, delays

def normalizeAudio(audioMatrix):
    normalizedAudioMatrix = audioMatrix.copy()
    for micIndex in range(3):
        audio = normalizedAudioMatrix[:, micIndex]
        averageVolume = np.sqrt(np.mean(audio ** 2))

        if averageVolume > 1e-10:                      #only required if channel has audio, avoid dividing 0
            normalizedAudioMatrix[:, micIndex] = audio / averageVolume

    return normalizedAudioMatrix

class DelayAndSumBeamformer:
    def __init__(self, micPositions):
        self.micPositions = np.array(micPositions, dtype=np.float64)
        self.chunkSize = 2048
        self.hopSize = 512

    def beamform(self, audioMatrix, targetDegree):
        
        frequencyArray, _, audioData = signal.stft(   #get frequency arrays, volume and phase
            audioMatrix.T, 
            fs = sampleRate, 
            nperseg = self.chunkSize, 
            noverlap = self.chunkSize - self.hopSize,
            window = "hann"
        )

        targetRadians = np.deg2rad(targetDegree)    #calculate time delay between mics
        directionVector = np.array([np.cos(targetRadians), np.sin(targetRadians)])
        delays = self.micPositions @ directionVector / 343.0

        audioData = np.transpose(audioData, (1, 0, 2))   

        steeringVectors  = np.exp(-2j * np.pi * frequencyArray[:, None] * delays[None, :])
        beamformedAudioData = np.sum(np.conj(steeringVectors[:, :, None]) * audioData, axis=1) / 3

        _, beamformedAudio = signal.istft(
            beamformedAudioData, 
            fs = sampleRate, 
            nperseg = self.chunkSize, 
            noverlap = self.chunkSize - self.hopSize,
            window = "hann"
        )
        
        return beamformedAudio

class MVDRBeamformer:
    def __init__(self, micPositions):
        self.micPositions = np.array(micPositions, dtype=np.float64)
        self.chunkSize = 2048
        self.hopSize = 512
        self.bins = self.chunkSize // 2 + 1
        self.freqs = np.fft.rfftfreq(self.chunkSize, d=1.0 / sampleRate)
        self.diagonalLoading = 0.01
        self.noiseMatrix = None

    def estimateNoise(self, noiseAudio):
        noiseAudio = normalizeAudio(noiseAudio)

        _, timeFrames, audioData = signal.stft(
            noiseAudio.T,
            fs = sampleRate,
            nperseg = self.chunkSize,
            noverlap = self.chunkSize - self.hopSize,
            window = "hann"
        )

        chunks = len(timeFrames)
        self.noiseMatrix = np.zeros((self.bins, 3, 3), dtype=complex)

        for i in range(chunks):
            timeFrame = audioData[:, :, i]
            for frequencyIdx in range(self.bins):
                micValues = timeFrame[:, frequencyIdx].reshape(-1, 1) 
                self.noiseMatrix[frequencyIdx] += micValues @ micValues.conj().T

        self.noiseMatrix /= max(chunks, 1) # normalization for average noise over time

        for frequencyIdx in range(self.bins):
            noiseEnergy = np.real(np.trace(self.noiseMatrix[frequencyIdx]))
            scaledNoiseEnergy = noiseEnergy * self.diagonalLoading / 3
            self.noiseMatrix[frequencyIdx] += max(scaledNoiseEnergy, 1e-10) * np.eye(3)

    def beamform(self, audioMatrix, targetDegree):

        normalizedAudioMatrix = normalizeAudio(audioMatrix)
        rad = np.deg2rad(targetDegree)
        directionVector = np.array([np.cos(rad), np.sin(rad)])
        delays = self.micPositions @ directionVector / speedSound #calculate time delay between mics

        weights = np.zeros((self.bins, 3), dtype=complex)
        for frequencyIdx in range(self.bins):
            steeringVector = np.exp(-2j * np.pi * self.freqs[frequencyIdx] * delays).reshape(-1, 1)    
            try:
                inversedNoise = np.linalg.inv(self.noiseMatrix[frequencyIdx])
                weights[frequencyIdx, :] = (inversedNoise @ steeringVector / (steeringVector.conj().T @ inversedNoise @ steeringVector + 1e-10)).flatten() # apply the weight equation
            except np.linalg.LinAlgError:
                weights[frequencyIdx, :] = steeringVector.flatten() / 3

        _, timeFrames, audioData = signal.stft(
            normalizedAudioMatrix.T,
            fs = sampleRate,
            nperseg = self.chunkSize,
            noverlap = self.chunkSize - self.hopSize,
            window = "hann"
        )

        chunks = len(timeFrames)
        beamformedData = np.zeros((self.bins, chunks), dtype=complex)

        for i in range(chunks):
            timeFrame = audioData[:, :, i]
            for frequencyIdx in range(self.bins):
                beamformedData[frequencyIdx, i] = weights[frequencyIdx, :].conj() @ timeFrame[:, frequencyIdx] #apply filter with weights

        _, beamformedAudio = signal.istft(
            beamformedData,
            fs = sampleRate,
            nperseg = self.chunkSize,
            noverlap = self.chunkSize - self.hopSize,
            window = "hann"
        )

        return beamformedAudio

def detectSpeechActivity(audio):
    frameLength = int(20 * sampleRate / 1000)
    frames = len(audio) // frameLength

    if frames == 0:
        return 0.0, np.array([], dtype=bool)

    frameEnergies = np.array([10 * np.log10(np.mean(audio[i * frameLength:(i + 1) * frameLength] ** 2) + 1e-10) for i in range(frames)])
    
    threshold = max(-40.0, np.median(frameEnergies) - 12)
    speechLabels = frameEnergies > threshold # frames above threshold are marked as speech, below as noise

    return float(np.mean(speechLabels) * 100), speechLabels

def computeSNRFromVAD(audio, speechLabels):

    frameLength = int(20 * sampleRate / 1000)
    frames = len(audio) // frameLength
    
    if frames < 5:
        return 0.0
    
    frames = min(frames, len(speechLabels))

    frameEnergies = np.array([np.mean(audio[i * frameLength:(i + 1) * frameLength] ** 2) for i in range(frames)])

    speechMask = speechLabels[:frames]
    noiseMask = ~speechMask

    if np.any(speechMask) and np.any(noiseMask):
        speechPower = np.mean(frameEnergies[speechMask])
        noisePower = np.mean(frameEnergies[noiseMask])
        
        if noisePower > 1e-10 and speechPower > 1e-10:
            return float(10 * np.log10(speechPower / noisePower))
            
    return 0.0
