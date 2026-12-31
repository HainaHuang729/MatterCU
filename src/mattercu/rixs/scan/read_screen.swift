import Foundation
import Vision
import ImageIO

// Read local PNG data from stdin. Output text lines with normalised top-left boxes.
let bytes = FileHandle.standardInput.readDataToEndOfFile()
guard let source = CGImageSourceCreateWithData(bytes as CFData, nil),
      let cg = CGImageSourceCreateImageAtIndex(source,0,nil) else { exit(2) }
let req = VNRecognizeTextRequest()
req.recognitionLevel = .accurate
req.usesLanguageCorrection = false
req.recognitionLanguages = ["en-US"]
req.minimumTextHeight = 0.006
do { try VNImageRequestHandler(cgImage:cg, options:[:]).perform([req]) } catch {exit(3)}
let rows = req.results?.compactMap { obs -> [String:Any]? in
    guard let cand = obs.topCandidates(1).first else {return nil}
    let r = obs.boundingBox
    return ["text":cand.string,"score":cand.confidence,
            "box":[r.minX,1-r.maxY,r.maxX,1-r.minY]]
} ?? []
FileHandle.standardOutput.write(try JSONSerialization.data(withJSONObject:rows))
