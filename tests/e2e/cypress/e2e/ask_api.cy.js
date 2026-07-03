/// <reference types="cypress" />

describe("POST /ask endpoint", () => {
  it("rejects empty query with 400", () => {
    cy.request({
      method: "POST",
      url: "/ask",
      body: { query: "" },
      failOnStatusCode: false,
    }).then((resp) => {
      expect(resp.status).to.eq(400);
      expect(resp.body.error).to.contain("query is required");
    });
  });

  it("rejects missing query field with 400", () => {
    cy.request({
      method: "POST",
      url: "/ask",
      body: {},
      failOnStatusCode: false,
    }).then((resp) => {
      expect(resp.status).to.eq(400);
    });
  });

  it("rejects query over 10000 chars with 400", () => {
    cy.request({
      method: "POST",
      url: "/ask",
      body: { query: "x".repeat(10001) },
      failOnStatusCode: false,
    }).then((resp) => {
      expect(resp.status).to.eq(400);
      expect(resp.body.error).to.contain("too long");
    });
  });
});
