/// <reference types="cypress" />

describe("Health and status endpoints", () => {
  it("GET /api/health returns 200 with status ok", () => {
    cy.request("/api/health").then((resp) => {
      expect(resp.status).to.eq(200);
      expect(resp.body.status).to.eq("ok");
    });
  });

  it("GET /api/status returns system config", () => {
    cy.request("/api/status").then((resp) => {
      expect(resp.status).to.eq(200);
      expect(resp.body).to.have.property("specialist_endpoint");
      expect(resp.body).to.have.property("jobs");
    });
  });
});
