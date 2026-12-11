
const assert = require("node:assert/strict");

// ==============================================
// ORIGINAL BACKEND ENDPOINT MAPPING
// ==============================================

const ENDPOINT_META = {

    "GET /api/users/:id": {
        complexity_score: 1,
        db_query_count: 1,
    },

    "GET /api/orders/:id": {
        complexity_score: 1,
        db_query_count: 1,
    },

    "POST /api/orders": {
        complexity_score: 2,
        db_query_count: 2,
    },

    "PATCH /api/orders/:id/status": {
        complexity_score: 2,
        db_query_count: 2,
    },

    "GET /api/reports/user-orders": {
        complexity_score: 3,
        db_query_count: 1,
    },

    "GET /api/analytics/order-summary": {
        complexity_score: 3,
        db_query_count: 1,
    },

};


// ==============================================
// SAME NORMALISATION AS metricsCollector.js
// ==============================================

function normalizePath(url) {

    return url
        .split("?")[0]
        .replace(/\/\d+/g, "/:id")
        .replace(/\/[0-9a-fA-F-]{36}/g, "/:uuid");

}


// ==============================================
// PRE-ROUTING FEATURE EXTRACTION
// ==============================================

function extractRequestFeatures(
    method,
    url,
    headers = {}
) {

    const endpointId =
        `${method} ${normalizePath(url)}`;

    const metadata = ENDPOINT_META[endpointId];

    if (!metadata) {

        throw new Error(
            `Unsupported endpoint: ${endpointId}`
        );

    }

    const contentLength =
        headers["content-length"];

    if (
        contentLength !== undefined &&
        (
            !/^\d+$/.test(String(contentLength)) ||
            !Number.isSafeInteger(Number(contentLength))
        )
    ) {

        throw new Error("Invalid Content-Length");

    }

    const payloadSize = contentLength
        ? +(Number(contentLength) / 1024).toFixed(3)
        : 0;

    return {

        endpoint_id: endpointId,

        http_method: method,

        complexity_score:
            metadata.complexity_score,

        db_query_count:
            metadata.db_query_count,

        payload_size_kb: payloadSize,

    };

}


// ==============================================
// VERIFICATION TEST CASES
// ==============================================

const TEST_CASES = [

    {
        method: "GET",
        url: "/api/users/25",
        length: undefined,
        endpoint: "GET /api/users/:id",
        complexity: 1,
        db: 1,
        payload: 0,
    },

    {
        method: "GET",
        url: "/api/orders/10",
        length: undefined,
        endpoint: "GET /api/orders/:id",
        complexity: 1,
        db: 1,
        payload: 0,
    },

    {
        method: "POST",
        url: "/api/orders",
        length: "64",
        endpoint: "POST /api/orders",
        complexity: 2,
        db: 2,
        payload: 0.063,
    },

    {
        method: "PATCH",
        url: "/api/orders/10/status",
        length: "22",
        endpoint: "PATCH /api/orders/:id/status",
        complexity: 2,
        db: 2,
        payload: 0.021,
    },

    {
        method: "GET",
        url: "/api/reports/user-orders",
        length: undefined,
        endpoint: "GET /api/reports/user-orders",
        complexity: 3,
        db: 1,
        payload: 0,
    },

    {
        method: "GET",
        url: "/api/analytics/order-summary",
        length: undefined,
        endpoint: "GET /api/analytics/order-summary",
        complexity: 3,
        db: 1,
        payload: 0,
    },

    {
        method: "GET",
        url: "/api/users/100?include=orders",
        length: undefined,
        endpoint: "GET /api/users/:id",
        complexity: 1,
        db: 1,
        payload: 0,
    },

];


// ==============================================
// EXECUTE TESTS
// ==============================================

const results = [];

for (const test of TEST_CASES) {

    const features = extractRequestFeatures(

        test.method,

        test.url,

        {
            "content-length": test.length
        }

    );

    assert.deepEqual(features, {

        endpoint_id: test.endpoint,

        http_method: test.method,

        complexity_score: test.complexity,

        db_query_count: test.db,

        payload_size_kb: test.payload,

    });

    results.push({

        request: `${test.method} ${test.url}`,

        ...features,

        status: "PASS",

    });

}


// ==============================================
// NEGATIVE TESTS
// ==============================================

assert.throws(

    () => extractRequestFeatures(
        "DELETE",
        "/api/users/25"
    ),

    /Unsupported endpoint/

);

assert.throws(

    () => extractRequestFeatures(
        "GET",
        "/api/unknown"
    ),

    /Unsupported endpoint/

);

assert.throws(

    () => extractRequestFeatures(
        "POST",
        "/api/orders",
        {
            "content-length": "-20"
        }
    ),

    /Invalid Content-Length/

);


// ==============================================
// FINAL OUTPUT
// ==============================================

console.table(results);

console.log(
    "\nUnsupported endpoint tests: PASS"
);

console.log(
    "Invalid payload header test: PASS"
);

console.log(
    "\nALL REQUEST CONTEXT TESTS PASSED"
);
