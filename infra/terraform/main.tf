resource "random_string" "suffix" {
  length  = 6
  upper   = false
  special = false
}

locals {
  name  = "${var.prefix}-${random_string.suffix.result}"
  flat  = "${var.prefix}${random_string.suffix.result}"
  image = "${azurerm_container_registry.acr.login_server}/rag-lab:${var.image_tag}"
  tags  = { project = "rag-lab" }
}

resource "azurerm_resource_group" "rg" {
  name     = "rg-${local.name}"
  location = var.location
  tags     = local.tags
}

resource "azurerm_log_analytics_workspace" "logs" {
  name                = "log-${local.name}"
  location            = azurerm_resource_group.rg.location
  resource_group_name = azurerm_resource_group.rg.name
  sku                 = "PerGB2018"
  retention_in_days   = 30
  tags                = local.tags
}

# ---------------- registry, pulled with a managed identity (no admin password) ----------------
resource "azurerm_container_registry" "acr" {
  name                = "acr${local.flat}"
  resource_group_name = azurerm_resource_group.rg.name
  location            = azurerm_resource_group.rg.location
  sku                 = "Basic"
  admin_enabled       = false
  tags                = local.tags
}

resource "azurerm_user_assigned_identity" "apps" {
  name                = "id-${local.name}"
  resource_group_name = azurerm_resource_group.rg.name
  location            = azurerm_resource_group.rg.location
  tags                = local.tags
}

# least privilege: the apps can only pull images, nothing else in the subscription
resource "azurerm_role_assignment" "acr_pull" {
  scope                = azurerm_container_registry.acr.id
  role_definition_name = "AcrPull"
  principal_id         = azurerm_user_assigned_identity.apps.principal_id
}

# ---------------- storage: documents and indexes on an Azure Files share mounted at /data ----------------
resource "azurerm_storage_account" "data" {
  name                            = "st${local.flat}"
  resource_group_name             = azurerm_resource_group.rg.name
  location                        = azurerm_resource_group.rg.location
  account_tier                    = "Standard"
  account_replication_type        = "LRS"
  min_tls_version                 = "TLS1_2"
  allow_nested_items_to_be_public = false
  tags                            = local.tags
}

resource "azurerm_storage_share" "data" {
  name               = "raglab-data"
  storage_account_id = azurerm_storage_account.data.id
  quota              = 5
}

# Created through azapi because Azure now defaults new environments to "Express" mode, which refuses Azure Files
# mounts, and azurerm cannot set the mode. WorkloadProfiles + the Consumption profile still scales to zero.
resource "azapi_resource" "env" {
  type      = "Microsoft.App/managedEnvironments@2026-07-01"
  name      = "cae-${local.name}-wp"
  parent_id = azurerm_resource_group.rg.id
  location  = azurerm_resource_group.rg.location
  tags      = local.tags
  body = {
    properties = {
      environmentMode  = "WorkloadProfiles"
      workloadProfiles = [{ name = "Consumption", workloadProfileType = "Consumption" }]
      appLogsConfiguration = {
        destination = "log-analytics"
        logAnalyticsConfiguration = {
          customerId = azurerm_log_analytics_workspace.logs.workspace_id
          sharedKey  = azurerm_log_analytics_workspace.logs.primary_shared_key
        }
      }
    }
  }
  schema_validation_enabled = false
}

resource "azurerm_container_app_environment_storage" "data" {
  name                         = "raglab-data"
  container_app_environment_id = azapi_resource.env.id
  account_name                 = azurerm_storage_account.data.name
  share_name                   = azurerm_storage_share.data.name
  access_key                   = azurerm_storage_account.data.primary_access_key
  access_mode                  = "ReadWrite"
}

# ---------------- API ----------------
resource "azurerm_container_app" "api" {
  count                        = var.deploy_apps ? 1 : 0
  name                         = "ca-${var.prefix}-api"
  container_app_environment_id = azapi_resource.env.id
  resource_group_name          = azurerm_resource_group.rg.name
  workload_profile_name        = "Consumption"
  revision_mode                = "Single"
  tags                         = local.tags

  identity {
    type         = "UserAssigned"
    identity_ids = [azurerm_user_assigned_identity.apps.id]
  }

  registry {
    server   = azurerm_container_registry.acr.login_server
    identity = azurerm_user_assigned_identity.apps.id
  }

  secret {
    name  = "api-keys"
    value = var.api_keys == "" ? "unset:none" : var.api_keys
  }

  ingress {
    external_enabled = true
    target_port      = 8000
    transport        = "auto"
    traffic_weight {
      latest_revision = true
      percentage      = 100
    }
  }

  template {
    # one replica: SQLite docstore on the share and the in-memory eval-run registry are single-writer
    min_replicas = 0
    max_replicas = 1

    container {
      name   = "api"
      image  = local.image
      cpu    = 1.0
      memory = "2Gi"
      args   = ["api"]

      env {
        name  = "RAGLAB_PUBLIC_DEMO"
        value = "1"
      }
      env {
        name        = "RAGLAB_API_KEYS"
        secret_name = "api-keys"
      }
      env {
        name  = "RAGLAB_DATA_DIR"
        value = "/data"
      }
      env {
        name  = "RAGLAB_STORE"
        value = "faiss"
      }

      volume_mounts {
        name = "data"
        path = "/data"
      }

      liveness_probe {
        transport        = "HTTP"
        path             = "/healthz"
        port             = 8000
        initial_delay    = 20
        interval_seconds = 30
      }
    }

    volume {
      name         = "data"
      storage_type = "AzureFile"
      storage_name = azurerm_container_app_environment_storage.data.name
      # nobrl: SQLite byte-range locks are not supported over SMB
      mount_options = "nobrl,uid=1000,gid=1000,dir_mode=0770,file_mode=0660,mfsymlinks,cache=strict"
    }
  }

  depends_on = [azurerm_role_assignment.acr_pull]
}

# ---------------- dashboard ----------------
resource "azurerm_container_app" "dashboard" {
  count                        = var.deploy_apps ? 1 : 0
  name                         = "ca-${var.prefix}-dashboard"
  container_app_environment_id = azapi_resource.env.id
  resource_group_name          = azurerm_resource_group.rg.name
  workload_profile_name        = "Consumption"
  revision_mode                = "Single"
  tags                         = local.tags

  identity {
    type         = "UserAssigned"
    identity_ids = [azurerm_user_assigned_identity.apps.id]
  }

  registry {
    server   = azurerm_container_registry.acr.login_server
    identity = azurerm_user_assigned_identity.apps.id
  }

  ingress {
    external_enabled = true
    target_port      = 8501
    transport        = "auto"
    traffic_weight {
      latest_revision = true
      percentage      = 100
    }
  }

  template {
    min_replicas = 0
    max_replicas = 1
    container {
      name   = "dashboard"
      image  = local.image
      cpu    = 0.5
      memory = "1Gi"
      args   = ["dashboard"]
      env {
        name  = "RAGLAB_API_URL"
        value = "https://${azurerm_container_app.api[0].ingress[0].fqdn}"
      }
    }
  }

  depends_on = [azurerm_role_assignment.acr_pull]
}

# ---------------- optional: Azure AI Search as the vector store ----------------
resource "azurerm_search_service" "search" {
  count               = var.enable_ai_search ? 1 : 0
  name                = "srch-${local.name}"
  resource_group_name = azurerm_resource_group.rg.name
  location            = azurerm_resource_group.rg.location
  sku                 = "free"
  tags                = local.tags
}
