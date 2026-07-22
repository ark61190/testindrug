from pathlib import Path


JAVA_REF = Path("java_mcp_reference")
MCP_SERVER = JAVA_REF / "src/main/java/org/bcbsal/druglookup/mcp/DrugFormularyMCPServer.java"
RESOLVER = JAVA_REF / "src/main/java/org/bcbsal/druglookup/mcp/CoverageDisplayResolver.java"
APP = JAVA_REF / "src/main/java/org/bcbsal/druglookup/DrugFormularyMcpApplication.java"
CONFIG = JAVA_REF / "src/main/resources/application.yml"


def test_java_reference_uses_compilable_class_filenames():
    assert MCP_SERVER.exists()
    assert RESOLVER.exists()
    assert "public class DrugFormularyMCPServer" in MCP_SERVER.read_text()
    assert "public class CoverageDisplayResolver" in RESOLVER.read_text()


def test_java_reference_has_runnable_spring_boot_entrypoint():
    source = APP.read_text()
    config = CONFIG.read_text()

    assert "@SpringBootApplication" in source
    assert "scanBasePackages = \"org.bcbsal.druglookup\"" in source
    assert "context-path: /prime-drug-rest-api" in config


def test_java_mcp_server_supports_rest_and_json_rpc_mcp_calls():
    source = MCP_SERVER.read_text()

    assert "public Map<String, Object> jsonRpc" in source
    assert "case \"initialize\"" in source
    assert "case \"tools/list\"" in source
    assert "case \"tools/call\"" in source
    assert "value = \"/tools/list\"" in source
    assert "value = \"/tools/call\"" in source


def test_java_get_plans_resolves_plan_name_without_service_type():
    source = MCP_SERVER.read_text()

    assert '"required", List.of("year")' in source
    assert '"planName"' in source
    assert 'new String[]{"U65"}' in source
    assert 'new String[]{"O65"}' in source
    assert 'contextUpdates.put("serviceType", serviceType)' in source
    assert 'contextUpdates.put("planUserConfirmed", true)' in source
