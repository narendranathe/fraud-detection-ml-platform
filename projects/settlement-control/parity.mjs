import {reconcile} from './replay.mjs';
import cases from './cases.json' with {type:'json'};
import assert from 'node:assert/strict';
for(const {events,result} of Object.values(cases)) assert.deepEqual(reconcile(events),result);
console.log('All five web replays match SQLite');
