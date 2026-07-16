class PCMProcessor extends AudioWorkletProcessor {
    constructor() {
        super();
        this.tempBuffer = new Float32Array(0);
        this.frameSize = 512;
    }

    process(inputs) {
        const input = inputs[0][0];
        if (!input) return true;

        const combinedBuffer = new Float32Array(this.tempBuffer.length + input.length);
        combinedBuffer.set(this.tempBuffer);
        combinedBuffer.set(input, this.tempBuffer.length);
        this.tempBuffer = combinedBuffer;
                        
        while (this.tempBuffer.length >= this.frameSize) {
            const slicedChunk = this.tempBuffer.slice(0, this.frameSize);
            this.port.postMessage(slicedChunk);
            this.tempBuffer = this.tempBuffer.slice(this.frameSize);
        }

        return true;
    }
}
registerProcessor("pcm-processor", PCMProcessor);