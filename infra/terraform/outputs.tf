output "resource_group" { value = azurerm_resource_group.rg.name }
output "registry" { value = azurerm_container_registry.acr.login_server }
output "api_url" { value = var.deploy_apps ? "https://${azurerm_container_app.api[0].ingress[0].fqdn}" : null }
output "dashboard_url" { value = var.deploy_apps ? "https://${azurerm_container_app.dashboard[0].ingress[0].fqdn}" : null }
output "search_endpoint" {
  value = var.enable_ai_search ? "https://${azurerm_search_service.search[0].name}.search.windows.net" : null
}
