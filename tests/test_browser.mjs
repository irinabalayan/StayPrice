import assert from 'node:assert/strict';
import fs from 'node:fs';
import {predictRow} from '../docs/predictor.mjs';
const read = path => JSON.parse(fs.readFileSync(new URL(path,import.meta.url),'utf8'));
const data = read('../docs/data.json'), model=read('../docs/model.json'), samples=read('./synthetic_examples.json');
assert.equal(model.tree_count,700);
assert.equal(data.features.length,50);
samples.rows.forEach((row,i)=>assert.ok(Math.abs(predictRow(model,data,row)-samples.pred[i])<1e-5));
console.log('PASS: original-model browser predictions agree with native Python for all synthetic inputs.');
