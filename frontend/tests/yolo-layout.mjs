import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import ts from 'typescript'

const source = await readFile(new URL('../src/lib/yoloPost.ts', import.meta.url), 'utf8')
const js = ts.transpile(source, { module: ts.ModuleKind.ES2022, target: ts.ScriptTarget.ES2022 })
const { isRowOutput, parseDetections, fitParams, smallObjectTiles, suppressDuplicates } = await import(`data:text/javascript;base64,${Buffer.from(js).toString('base64')}`)
assert.equal(isRowOutput([1, 84, 8400], 80), false)
assert.equal(isRowOutput([1, 8400, 84], 80), false)
assert.equal(isRowOutput([1, 300, 6], 80), true)
const data = new Float32Array(84 * 2)
data[0] = 320; data[2] = 320; data[4] = 100; data[6] = 100; data[8] = 0.9
const boxes = parseDetections(data, 640, 640, fitParams(640, 640, 640, 'letterbox'), 0.25, 0.45, Array.from({ length: 80 }, (_, i) => i === 0 ? 'person' : String(i)), [1, 84, 2])
assert.equal(boxes.length, 1)
assert.equal(boxes[0].class_name, 'person')
console.log('YOLO output layout tests passed')

// Regression: a 480px photograph is smaller than the 640px model input,
// but its objects still become larger relative to the model through cropping.
const tiles = smallObjectTiles(480, 480)
assert.equal(tiles.length, 5)
assert.deepEqual(tiles[0], { x: 120, y: 120, width: 240, height: 240 })
for (const [x, y] of [[0, 0], [479, 479], [479, 0], [0, 479], [240, 240]]) {
  assert.ok(tiles.some(t => x >= t.x && x < t.x + t.width && y >= t.y && y < t.y + t.height))
}
assert.deepEqual(smallObjectTiles(40, 40), [])
const portrait = smallObjectTiles(301, 601)
assert.ok(portrait.every(t => t.x >= 0 && t.y >= 0 && t.x + t.width <= 301 && t.y + t.height <= 601))
assert.ok(portrait.some(t => t.x + t.width === 301 && t.y + t.height === 601))
const frameBox = { class_id: 0, class_name: 'person', confidence: 0.7, bbox: [100, 150, 140, 220] }
const cropBox = { ...frameBox, confidence: 0.9, bbox: [101, 150, 141, 220] }
assert.deepEqual(suppressDuplicates([frameBox, cropBox], 0.45), [cropBox])
console.log('Small-object scan geometry and duplicate tests passed')
