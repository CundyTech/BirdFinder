const fs = require('node:fs');
const path = require('node:path');

const reportPath = path.resolve(__dirname, '..', '..', 'client', 'coverage', 'lcov.info');
const report = fs.readFileSync(reportPath, 'utf8');
const normalizedReport = report
  .split(/\r?\n/)
  .map((line) => {
    if (!line.startsWith('SF:')) return line;

    const sourcePath = line.slice(3).replace(/\\/g, '/');
    if (sourcePath.startsWith('src/')) return `SF:client/${sourcePath}`;
    if (sourcePath === 'App.js') return 'SF:client/App.js';
    return `SF:${sourcePath}`;
  })
  .join('\n');

fs.writeFileSync(reportPath, normalizedReport);
